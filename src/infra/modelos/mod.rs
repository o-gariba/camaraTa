//! Gerenciador de modelos 100% abertos com download atômico e verificação SHA-256.
//!
//! Nenhum modelo exige conta ou token proprietário (`HF_TOKEN` eliminado).

use std::fs::{self, File};
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::time::Duration;

use sha2::{Digest, Sha256};
use thiserror::Error;

/// Erros de gerenciamento, download ou verificação de integridade dos modelos.
#[derive(Debug, Error)]
pub enum ErroModelo {
    #[error("falha de IO em {caminho}: {origem}")]
    Io {
        caminho: PathBuf,
        #[source]
        origem: io::Error,
    },
    #[error("falha de download para {nome}: {detalhe}")]
    Download { nome: String, detalhe: String },
    #[error("integridade SHA-256 invalida para {nome}: esperado {esperado}, obtido {obtido}")]
    Sha256Invalido {
        nome: String,
        esperado: String,
        obtido: String,
    },
    #[error(
        "modelo obrigatorio ausente ({nome}) em {caminho}. Execute 'camaraTa configurar' primeiro."
    )]
    Ausente { nome: String, caminho: PathBuf },
}

/// Especificação imutável de um artefato de modelo livre.
#[derive(Debug, Clone, Copy)]
pub struct EspecificacaoModelo {
    pub id: &'static str,
    pub arquivo: &'static str,
    pub descricao: &'static str,
    pub url: &'static str,
    pub sha256: &'static str,
    pub tamanho_aprox_mib: u32,
}

/// Modelo principal de transcrição: Whisper Large v3 Turbo quantizado Q5_0 (~574 MiB, MIT).
pub const MODELO_WHISPER_TURBO: EspecificacaoModelo = EspecificacaoModelo {
    id: "whisper-large-v3-turbo-q5_0",
    arquivo: "ggml-large-v3-turbo-q5_0.bin",
    descricao: "Whisper Large v3 Turbo (GGML Q5_0, PT-BR de alta precisao)",
    url: "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-large-v3-turbo-q5_0.bin",
    sha256: "394221709cd5ad1f40c46e6031ca61bce88931e6e088c188294c6d5a55ffa7e2",
    tamanho_aprox_mib: 574,
};

/// Detector de atividade de voz: Silero VAD v5 ONNX (~2 MiB, MIT).
pub const MODELO_SILERO_VAD: EspecificacaoModelo = EspecificacaoModelo {
    id: "silero-vad-v5",
    arquivo: "silero_vad_v5.onnx",
    descricao: "Silero VAD v5 ONNX (eliminacao de silencios e alucinacoes)",
    url: "https://raw.githubusercontent.com/snakers4/silero-vad/master/src/silero_vad/data/silero_vad.onnx",
    sha256: "f6f4407b41e05e277e7f5cfd9b9ae957b1dfe763c6076a934734c0b448e09b31",
    tamanho_aprox_mib: 2,
};

/// Segmentador de turnos de fala: pyannote-segmentation-3.0 ONNX (~6 MiB, MIT, sem HF_TOKEN).
pub const MODELO_PYANNOTE_SEG: EspecificacaoModelo = EspecificacaoModelo {
    id: "pyannote-segmentation-3.0",
    arquivo: "pyannote-segmentation-3.0.onnx",
    descricao: "Pyannote Segmentation 3.0 ONNX (segmentacao de locutores offline)",
    url: "https://huggingface.co/csukuangfj/sherpa-onnx-pyannote-segmentation-3-0/resolve/main/model.onnx",
    sha256: "220ad67ca923bef2fa91f2390c786097bf305bceb5e261d4af67b38e938e1079",
    tamanho_aprox_mib: 6,
};

/// Extrator de embeddings de voz: WeSpeaker ResNet34 ONNX (~26 MiB, Apache-2.0).
pub const MODELO_WESPEAKER: EspecificacaoModelo = EspecificacaoModelo {
    id: "wespeaker-resnet34",
    arquivo: "wespeaker_en_voxceleb_resnet34.onnx",
    descricao: "WeSpeaker ResNet34 ONNX (vetores de voz para diarizacao e assinaturas)",
    url: "https://huggingface.co/csukuangfj/speaker-embedding-models/resolve/main/wespeaker_en_voxceleb_resnet34.onnx",
    sha256: "6928c40c3b5c695352998c261cb6f2250c4e52a991e324c0f63c2e10fe7c31f8",
    tamanho_aprox_mib: 26,
};

/// Lista completa dos modelos obrigatórios para o pipeline offline.
pub const TODOS_MODELOS_PADRAO: &[EspecificacaoModelo] = &[
    MODELO_SILERO_VAD,
    MODELO_PYANNOTE_SEG,
    MODELO_WESPEAKER,
    MODELO_WHISPER_TURBO,
];

/// Conjunto resolvido de caminhos dos modelos já instalados localmente.
#[derive(Debug, Clone)]
pub struct CaminhosModelos {
    pub whisper: PathBuf,
    pub silero_vad: PathBuf,
    pub pyannote_seg: PathBuf,
    pub wespeaker: PathBuf,
}

impl CaminhosModelos {
    /// Verifica a presença de todos os modelos no cache local (100% offline).
    pub fn localizar_no_cache(dir_modelos: &Path) -> Result<Self, ErroModelo> {
        let checar = |spec: &EspecificacaoModelo| -> Result<PathBuf, ErroModelo> {
            let p = dir_modelos.join(spec.arquivo);
            if p.is_file() {
                Ok(p)
            } else {
                Err(ErroModelo::Ausente {
                    nome: spec.id.to_string(),
                    caminho: p,
                })
            }
        };

        Ok(Self {
            whisper: checar(&MODELO_WHISPER_TURBO)?,
            silero_vad: checar(&MODELO_SILERO_VAD)?,
            pyannote_seg: checar(&MODELO_PYANNOTE_SEG)?,
            wespeaker: checar(&MODELO_WESPEAKER)?,
        })
    }
}

/// Calcula o hash SHA-256 em streaming (64 KiB por bloco) sem carregar o arquivo todo na RAM.
pub fn calcular_sha256(caminho: &Path) -> Result<String, ErroModelo> {
    let mut arquivo = File::open(caminho).map_err(|origem| ErroModelo::Io {
        caminho: caminho.to_path_buf(),
        origem,
    })?;
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 65_536];
    loop {
        let lidos = arquivo.read(&mut buf).map_err(|origem| ErroModelo::Io {
            caminho: caminho.to_path_buf(),
            origem,
        })?;
        if lidos == 0 {
            break;
        }
        hasher.update(&buf[..lidos]);
    }
    Ok(hex::encode(hasher.finalize()))
}

/// Verifica se `caminho` corresponde exatamente ao SHA-256 esperado; apaga se `remover_se_invalido` for true.
pub fn verificar_sha256(
    nome: &str,
    caminho: &Path,
    sha256_esperado: &str,
    remover_se_invalido: bool,
) -> Result<(), ErroModelo> {
    let obtido = calcular_sha256(caminho)?;
    if !obtido.eq_ignore_ascii_case(sha256_esperado) {
        if remover_se_invalido {
            let _ = fs::remove_file(caminho);
        }
        return Err(ErroModelo::Sha256Invalido {
            nome: nome.to_string(),
            esperado: sha256_esperado.to_string(),
            obtido,
        });
    }
    Ok(())
}

/// Garante que um modelo exista no diretório local com SHA-256 válido, baixando apenas se ausente ou corrompido.
pub fn garantir_modelo(
    spec: &EspecificacaoModelo,
    dir_modelos: &Path,
    forcar_redownload: bool,
) -> Result<PathBuf, ErroModelo> {
    fs::create_dir_all(dir_modelos).map_err(|origem| ErroModelo::Io {
        caminho: dir_modelos.to_path_buf(),
        origem,
    })?;

    let destino = dir_modelos.join(spec.arquivo);
    if destino.is_file() && !forcar_redownload {
        eprint!("[modelos] Verificando SHA-256 de {}... ", spec.arquivo);
        match verificar_sha256(spec.id, &destino, spec.sha256, false) {
            Ok(()) => {
                eprintln!("OK (ja instalado)");
                return Ok(destino);
            }
            Err(_) => {
                eprintln!("hash divergente, baixando novamente...");
            }
        }
    }

    eprintln!(
        "[modelos] Baixando {} (~{} MiB)...",
        spec.descricao, spec.tamanho_aprox_mib
    );

    let cliente = reqwest::blocking::Client::builder()
        .connect_timeout(Duration::from_secs(30))
        .user_agent(concat!("camaraTa/", env!("CARGO_PKG_VERSION")))
        .build()
        .map_err(|e| ErroModelo::Download {
            nome: spec.id.to_string(),
            detalhe: e.to_string(),
        })?;

    let mut resposta = cliente
        .get(spec.url)
        .send()
        .map_err(|e| ErroModelo::Download {
            nome: spec.id.to_string(),
            detalhe: e.to_string(),
        })?;

    if !resposta.status().is_success() {
        return Err(ErroModelo::Download {
            nome: spec.id.to_string(),
            detalhe: format!("HTTP {}", resposta.status()),
        });
    }

    let total_bytes = resposta.content_length();
    let temporario = dir_modelos.join(format!("{}.part", spec.arquivo));
    let mut saida = File::create(&temporario).map_err(|origem| ErroModelo::Io {
        caminho: temporario.clone(),
        origem,
    })?;

    let mut hasher = Sha256::new();
    let mut buf = [0u8; 65_536];
    let mut baixados: u64 = 0;
    let mut ultimo_pct: u64 = 999;

    loop {
        let lidos = resposta.read(&mut buf).map_err(|e| ErroModelo::Download {
            nome: spec.id.to_string(),
            detalhe: e.to_string(),
        })?;
        if lidos == 0 {
            break;
        }
        saida
            .write_all(&buf[..lidos])
            .map_err(|origem| ErroModelo::Io {
                caminho: temporario.clone(),
                origem,
            })?;
        hasher.update(&buf[..lidos]);
        baixados += lidos as u64;

        if let Some(total) = total_bytes.filter(|&t| t > 0) {
            let pct = (baixados * 100) / total;
            if pct != ultimo_pct && (pct.is_multiple_of(10) || pct == 100) {
                eprint!(
                    "\r  Progresso {}: {}% ({:.1}/{:.1} MiB)",
                    spec.arquivo,
                    pct,
                    baixados as f64 / 1_048_576.0,
                    total as f64 / 1_048_576.0
                );
                let _ = io::stderr().flush();
                ultimo_pct = pct;
            }
        }
    }
    if total_bytes.is_some() {
        eprintln!();
    }

    saida.flush().map_err(|origem| ErroModelo::Io {
        caminho: temporario.clone(),
        origem,
    })?;
    drop(saida);

    let sha_obtido = hex::encode(hasher.finalize());
    if !sha_obtido.eq_ignore_ascii_case(spec.sha256) {
        let _ = fs::remove_file(&temporario);
        return Err(ErroModelo::Sha256Invalido {
            nome: spec.id.to_string(),
            esperado: spec.sha256.to_string(),
            obtido: sha_obtido,
        });
    }

    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = fs::set_permissions(&temporario, fs::Permissions::from_mode(0o600));
    }

    fs::rename(&temporario, &destino).map_err(|origem| ErroModelo::Io {
        caminho: destino.clone(),
        origem,
    })?;

    eprintln!("[modelos] {} verificado com SHA-256 OK.", spec.arquivo);
    Ok(destino)
}

#[cfg(test)]
mod tests {
    use tempfile::tempdir;

    use super::*;

    #[test]
    fn valida_sha256_correto_e_remove_arquivo_corrompido() {
        let dir = tempdir().expect("tempdir");
        let arq = dir.path().join("teste.bin");
        fs::write(&arq, b"camaraTa-offline").expect("write");

        let sha_real = calcular_sha256(&arq).expect("sha256");
        verificar_sha256("teste", &arq, &sha_real, true).expect("sha valido");
        assert!(arq.exists());

        let err = verificar_sha256("teste", &arq, "0000000000", true);
        assert!(matches!(err, Err(ErroModelo::Sha256Invalido { .. })));
        assert!(!arq.exists(), "arquivo corrompido deve ser removido");
    }
}
