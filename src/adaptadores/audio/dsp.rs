//! Pré-processamento DSP 100% em Rust puro para reuniões VoIP:
//! - Leitura de WAV estéreo sincronizado (L=Sistema, R=Mic) ou 2 WAVs separados 16 kHz.
//! - Filtro passa-banda biquad IIR (80 Hz – 7,5 kHz) estabilizando embeddings de voz.
//! - Cross-channel energy gate (janelas de 30 ms suprimindo vazamento sistema -> mic).
//! - Normalização RMS ativa por segmento pós-VAD com limiter seguro.

use std::f64::consts::PI;
use std::path::Path;

use hound::{SampleFormat, WavReader, WavSpec, WavWriter};
use thiserror::Error;

/// Taxa de amostragem canônica interna do `camaraTa` (16 kHz).
pub const TAXA_AMOSTRAGEM_HZ: u32 = 16_000;

/// Erros de leitura, escrita ou conversão de áudio WAV.
#[derive(Debug, Error)]
pub enum ErroAudio {
    #[error("falha ao abrir ou ler WAV em {caminho}: {origem}")]
    LeituraWav {
        caminho: String,
        #[source]
        origem: hound::Error,
    },
    #[error("falha ao gravar WAV em {caminho}: {origem}")]
    EscritaWav {
        caminho: String,
        #[source]
        origem: hound::Error,
    },
    #[error("formato WAV nao suportado: {0}")]
    FormatoInvalido(String),
}

/// Par de trilhas em ponto flutuante (`-1.0..=1.0`) já padronizadas em 16 kHz mono.
#[derive(Debug, Clone)]
pub struct AudioDualTrack {
    pub sistema: Vec<f32>,
    pub microfone: Option<Vec<f32>>,
}

/// Lê um WAV estéreo (L=Sistema, R=Mic) ou 1–2 WAVs separados, reamostrando para 16 kHz se necessário.
pub fn carregar_audio_dual_track(
    caminho_primario: &Path,
    caminho_mic_opcional: Option<&Path>,
) -> Result<AudioDualTrack, ErroAudio> {
    if let Some(mic_path) = caminho_mic_opcional {
        let sistema = ler_wav_mono_16k(caminho_primario)?;
        let microfone = if mic_path.exists() && mic_path.metadata().is_ok_and(|m| m.len() > 1000) {
            Some(ler_wav_mono_16k(mic_path)?)
        } else {
            None
        };
        return Ok(AudioDualTrack { sistema, microfone });
    }

    let reader = WavReader::open(caminho_primario).map_err(|origem| ErroAudio::LeituraWav {
        caminho: caminho_primario.display().to_string(),
        origem,
    })?;
    let spec = reader.spec();
    let canais = spec.channels as usize;
    let amostras = extrair_amostras_f32(reader, caminho_primario)?;

    if canais == 1 {
        let sistema = reamostrar_linear(&amostras, spec.sample_rate, TAXA_AMOSTRAGEM_HZ);
        return Ok(AudioDualTrack {
            sistema,
            microfone: None,
        });
    }

    if canais == 2 {
        let mut canal_l = Vec::with_capacity(amostras.len() / 2);
        let mut canal_r = Vec::with_capacity(amostras.len() / 2);
        for par in amostras.chunks_exact(2) {
            canal_l.push(par[0]);
            canal_r.push(par[1]);
        }
        let sistema = reamostrar_linear(&canal_l, spec.sample_rate, TAXA_AMOSTRAGEM_HZ);
        let mic = reamostrar_linear(&canal_r, spec.sample_rate, TAXA_AMOSTRAGEM_HZ);
        let mic_tem_sinal = calcular_rms(&mic) > 1e-5;
        return Ok(AudioDualTrack {
            sistema,
            microfone: if mic_tem_sinal { Some(mic) } else { None },
        });
    }

    Err(ErroAudio::FormatoInvalido(format!(
        "esperado 1 ou 2 canais, encontrado {canais}"
    )))
}

/// Lê um WAV arbitrário (1 ou 2 canais, int16/int32/float32) convertendo para mono 16 kHz.
pub fn ler_wav_mono_16k(caminho: &Path) -> Result<Vec<f32>, ErroAudio> {
    let reader = WavReader::open(caminho).map_err(|origem| ErroAudio::LeituraWav {
        caminho: caminho.display().to_string(),
        origem,
    })?;
    let spec = reader.spec();
    let canais = spec.channels as usize;
    let bruto = extrair_amostras_f32(reader, caminho)?;

    let mono = if canais == 1 {
        bruto
    } else {
        bruto
            .chunks_exact(canais)
            .map(|frame| frame.iter().sum::<f32>() / canais as f32)
            .collect()
    };

    Ok(reamostrar_linear(
        &mono,
        spec.sample_rate,
        TAXA_AMOSTRAGEM_HZ,
    ))
}

fn extrair_amostras_f32<R: std::io::Read>(
    mut reader: WavReader<R>,
    caminho: &Path,
) -> Result<Vec<f32>, ErroAudio> {
    let spec = reader.spec();
    let map_err = |origem| ErroAudio::LeituraWav {
        caminho: caminho.display().to_string(),
        origem,
    };

    match (spec.sample_format, spec.bits_per_sample) {
        (SampleFormat::Int, 16) => reader
            .samples::<i16>()
            .map(|s| s.map(|v| v as f32 / 32768.0).map_err(map_err))
            .collect(),
        (SampleFormat::Int, 24 | 32) => {
            let escala = (1_i64 << (spec.bits_per_sample - 1)) as f32;
            reader
                .samples::<i32>()
                .map(|s| s.map(|v| v as f32 / escala).map_err(map_err))
                .collect()
        }
        (SampleFormat::Float, 32) => reader
            .samples::<f32>()
            .map(|s| s.map_err(map_err))
            .collect(),
        _ => Err(ErroAudio::FormatoInvalido(format!(
            "{:?} {} bits",
            spec.sample_format, spec.bits_per_sample
        ))),
    }
}

/// Grava duas trilhas sincronizadas (L=Sistema, R=Mic) em um único WAV estéreo 16 kHz / 16-bit.
pub fn salvar_wav_estereo_16k(
    destino: &Path,
    sistema: &[f32],
    microfone: &[f32],
) -> Result<(), ErroAudio> {
    let spec = WavSpec {
        channels: 2,
        sample_rate: TAXA_AMOSTRAGEM_HZ,
        bits_per_sample: 16,
        sample_format: SampleFormat::Int,
    };
    let mut writer = WavWriter::create(destino, spec).map_err(|origem| ErroAudio::EscritaWav {
        caminho: destino.display().to_string(),
        origem,
    })?;

    let tamanho = sistema.len().max(microfone.len());
    for i in 0..tamanho {
        let l = (sistema.get(i).copied().unwrap_or(0.0).clamp(-1.0, 1.0) * 32767.0) as i16;
        let r = (microfone.get(i).copied().unwrap_or(0.0).clamp(-1.0, 1.0) * 32767.0) as i16;
        writer
            .write_sample(l)
            .map_err(|origem| ErroAudio::EscritaWav {
                caminho: destino.display().to_string(),
                origem,
            })?;
        writer
            .write_sample(r)
            .map_err(|origem| ErroAudio::EscritaWav {
                caminho: destino.display().to_string(),
                origem,
            })?;
    }
    writer.finalize().map_err(|origem| ErroAudio::EscritaWav {
        caminho: destino.display().to_string(),
        origem,
    })?;
    Ok(())
}

/// Reamostragem linear simples para padronização em 16 kHz.
pub fn reamostrar_linear(amostras: &[f32], taxa_origem: u32, taxa_destino: u32) -> Vec<f32> {
    if amostras.is_empty() || taxa_origem == taxa_destino || taxa_origem == 0 {
        return amostras.to_vec();
    }
    let razao = taxa_origem as f64 / taxa_destino as f64;
    let novo_len = ((amostras.len() as f64) / razao).round() as usize;
    let mut saida = Vec::with_capacity(novo_len);
    for i in 0..novo_len {
        let pos = i as f64 * razao;
        let idx = pos.floor() as usize;
        let frac = (pos - idx as f64) as f32;
        let a = amostras.get(idx).copied().unwrap_or(0.0);
        let b = amostras.get(idx + 1).copied().unwrap_or(a);
        saida.push(a + (b - a) * frac);
    }
    saida
}

/// Filtro biquad IIR de 2ª ordem em forma direta transposta II.
#[derive(Debug, Clone, Copy)]
struct Biquad {
    b0: f64,
    b1: f64,
    b2: f64,
    a1: f64,
    a2: f64,
    z1: f64,
    z2: f64,
}

impl Biquad {
    fn passa_alta(freq_hz: f64, taxa_hz: f64, q: f64) -> Self {
        let w0 = 2.0 * PI * freq_hz / taxa_hz;
        let cos_w0 = w0.cos();
        let alpha = w0.sin() / (2.0 * q);
        let a0 = 1.0 + alpha;
        Self {
            b0: ((1.0 + cos_w0) / 2.0) / a0,
            b1: (-(1.0 + cos_w0)) / a0,
            b2: ((1.0 + cos_w0) / 2.0) / a0,
            a1: (-2.0 * cos_w0) / a0,
            a2: (1.0 - alpha) / a0,
            z1: 0.0,
            z2: 0.0,
        }
    }

    fn passa_baixa(freq_hz: f64, taxa_hz: f64, q: f64) -> Self {
        let w0 = 2.0 * PI * freq_hz / taxa_hz;
        let cos_w0 = w0.cos();
        let alpha = w0.sin() / (2.0 * q);
        let a0 = 1.0 + alpha;
        Self {
            b0: ((1.0 - cos_w0) / 2.0) / a0,
            b1: (1.0 - cos_w0) / a0,
            b2: ((1.0 - cos_w0) / 2.0) / a0,
            a1: (-2.0 * cos_w0) / a0,
            a2: (1.0 - alpha) / a0,
            z1: 0.0,
            z2: 0.0,
        }
    }

    fn processar(&mut self, x: f32) -> f32 {
        let xf = f64::from(x);
        let y = self.b0 * xf + self.z1;
        self.z1 = self.b1 * xf - self.a1 * y + self.z2;
        self.z2 = self.b2 * xf - self.a2 * y;
        y as f32
    }
}

/// Aplica filtro passa-banda 80 Hz – 7,5 kHz (Butterworth 2ª ordem em cascata) em 16 kHz.
/// Remove ronco grave (<80 Hz) e ruídos ultrassônicos/aliasing (>7,5 kHz), estabilizando embeddings.
pub fn aplicar_passa_banda_voz(amostras: &[f32], taxa_hz: u32) -> Vec<f32> {
    let taxa = f64::from(taxa_hz);
    let q_butterworth = std::f64::consts::FRAC_1_SQRT_2;
    let mut hp = Biquad::passa_alta(80.0, taxa, q_butterworth);
    let mut lp = Biquad::passa_baixa(7_500.0_f64.min(taxa * 0.47), taxa, q_butterworth);

    amostras
        .iter()
        .map(|&s| lp.processar(hp.processar(s)).clamp(-1.0, 1.0))
        .collect()
}

/// Calcula o valor RMS de um bloco de amostras.
pub fn calcular_rms(amostras: &[f32]) -> f32 {
    if amostras.is_empty() {
        return 0.0;
    }
    let soma_quad: f64 = amostras.iter().map(|&s| f64::from(s) * f64::from(s)).sum();
    (soma_quad / amostras.len() as f64).sqrt() as f32
}

/// Normaliza o ganho RMS de um segmento ativo (pós-VAD) para alvo de fala (`~0.10`, ~-20 dBFS),
/// respeitando teto de ganho máximo (`10x`) e limitador suave para nunca distorcer nem amplificar silêncio.
pub fn normalizar_rms_segmento_ativo(segmento: &[f32], rms_alvo: f32) -> Vec<f32> {
    let rms_atual = calcular_rms(segmento);
    if rms_atual < 0.002 {
        return segmento.to_vec();
    }
    let ganho = (rms_alvo / rms_atual).clamp(0.25, 10.0);
    segmento
        .iter()
        .map(|&s| (s * ganho).clamp(-0.98, 0.98))
        .collect()
}

/// Aplica Cross-Channel Energy Gate em janelas de 30 ms (480 amostras a 16 kHz):
/// atenua o canal do microfone quando o canal do sistema está muito ativo e o microfone
/// apresenta apenas energia residual compatível com vazamento do alto-falante.
pub fn aplicar_gate_vazamento_cruzado(sistema: &[f32], microfone: &[f32]) -> Vec<f32> {
    const JANELA: usize = 480; // 30 ms a 16 kHz
    const LIMIAR_SISTEMA_ATIVO: f32 = 0.03;
    const RAZAO_VAZAMENTO_MAX: f32 = 0.28;
    const PISO_MIC_VOZ_PROPRIA: f32 = 0.025;

    let mut saida = microfone.to_vec();
    let total_janelas = microfone.len().div_ceil(JANELA);

    for idx in 0..total_janelas {
        let ini = idx * JANELA;
        let fim_mic = (ini + JANELA).min(microfone.len());
        let fim_sis = (ini + JANELA).min(sistema.len());
        if ini >= fim_sis {
            break;
        }
        let rms_sis = calcular_rms(&sistema[ini..fim_sis]);
        let rms_mic = calcular_rms(&microfone[ini..fim_mic]);

        if rms_sis >= LIMIAR_SISTEMA_ATIVO
            && rms_mic < PISO_MIC_VOZ_PROPRIA
            && (rms_mic / rms_sis) < RAZAO_VAZAMENTO_MAX
        {
            for amostra in &mut saida[ini..fim_mic] {
                *amostra *= 0.05;
            }
        }
    }

    saida
}

#[cfg(test)]
mod tests {
    use tempfile::tempdir;

    use super::*;

    fn senoide(freq_hz: f32, duracao_seg: f32, amp: f32) -> Vec<f32> {
        let n = (TAXA_AMOSTRAGEM_HZ as f32 * duracao_seg) as usize;
        (0..n)
            .map(|i| {
                amp * (2.0 * std::f32::consts::PI * freq_hz * i as f32 / TAXA_AMOSTRAGEM_HZ as f32)
                    .sin()
            })
            .collect()
    }

    #[test]
    fn passa_banda_atenua_ronco_20hz_e_preserva_voz_1000hz() {
        let grave = senoide(20.0, 0.5, 0.5);
        let voz = senoide(1000.0, 0.5, 0.5);

        let grave_filtrado = aplicar_passa_banda_voz(&grave, TAXA_AMOSTRAGEM_HZ);
        let voz_filtrada = aplicar_passa_banda_voz(&voz, TAXA_AMOSTRAGEM_HZ);

        // Ignora transiente inicial de 100 ms
        let rms_grave = calcular_rms(&grave_filtrado[1600..]);
        let rms_voz = calcular_rms(&voz_filtrada[1600..]);
        assert!(
            rms_grave < 0.08,
            "ronco 20Hz deveria ser atenuado: {rms_grave}"
        );
        assert!(rms_voz > 0.30, "voz 1kHz deveria ser preservada: {rms_voz}");
    }

    #[test]
    fn gate_cruzado_suprime_vazamento_mas_preserva_fala_propria() {
        let sis = senoide(440.0, 0.3, 0.40);
        let mic_vazamento = senoide(440.0, 0.3, 0.015);
        let mic_fala = senoide(300.0, 0.3, 0.12);

        let filtrado_vaz = aplicar_gate_vazamento_cruzado(&sis, &mic_vazamento);
        let filtrado_fala = aplicar_gate_vazamento_cruzado(&sis, &mic_fala);

        assert!(calcular_rms(&filtrado_vaz) < calcular_rms(&mic_vazamento) * 0.2);
        assert!((calcular_rms(&filtrado_fala) - calcular_rms(&mic_fala)).abs() < 1e-4);
    }

    #[test]
    fn normalizacao_rms_eleva_fala_baixa_sem_amplificar_silencio() {
        let fala_baixa = senoide(500.0, 0.2, 0.02);
        let silencio = vec![0.0005; 1600];

        let norm_fala = normalizar_rms_segmento_ativo(&fala_baixa, 0.10);
        let norm_sil = normalizar_rms_segmento_ativo(&silencio, 0.10);

        assert!((calcular_rms(&norm_fala) - 0.10).abs() < 0.01);
        assert_eq!(norm_sil, silencio);
    }

    #[test]
    fn salva_e_recarrega_wav_estereo_16k_preservando_canais() {
        let dir = tempdir().expect("tempdir");
        let arq = dir.path().join("reuniao_estereo.wav");
        let sis = senoide(440.0, 0.1, 0.4);
        let mic = senoide(880.0, 0.1, 0.2);

        salvar_wav_estereo_16k(&arq, &sis, &mic).expect("salvar estero");
        let carregado = carregar_audio_dual_track(&arq, None).expect("carregar estero");
        assert_eq!(carregado.sistema.len(), sis.len());
        assert!(carregado.microfone.is_some());
    }
}
