//! Captura dual-track PipeWire (Linux) com pausa/retomada interativa (`p` pausa/retoma, `q` encerra)
//! e consolidação final em um único WAV estéreo sincronizado (16 kHz / 16-bit / L=Sistema, R=Mic).

use std::fs;
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

use crossterm::event::{self, Event, KeyCode, KeyModifiers};
use crossterm::terminal::{disable_raw_mode, enable_raw_mode};
use thiserror::Error;

use crate::adaptadores::audio::dsp::{ler_wav_mono_16k, salvar_wav_estereo_16k};

/// Erros de captura de áudio via PipeWire.
#[derive(Debug, Error)]
pub enum ErroCaptura {
    #[error("pw-record nao encontrado no PATH. Verifique a instalacao do PipeWire.")]
    PwRecordAusente,
    #[error("falha ao iniciar gravacao PipeWire: {0}")]
    InicioProcesso(String),
    #[error("falha ao consolidar WAV estereo final: {0}")]
    Consolidacao(String),
    #[error("falha de terminal/IO: {0}")]
    Io(#[from] io::Error),
}

struct GuardaRawMode;

impl GuardaRawMode {
    fn ativar() -> Result<Self, io::Error> {
        enable_raw_mode()?;
        Ok(Self)
    }
}

impl Drop for GuardaRawMode {
    fn drop(&mut self) {
        let _ = disable_raw_mode();
    }
}

struct ParGravacao {
    proc_sis: Child,
    proc_mic: Child,
    arq_sis: PathBuf,
    arq_mic: PathBuf,
}

impl ParGravacao {
    fn iniciar(dir_tmp: &Path, indice: usize, alvo_mic: Option<&str>) -> Result<Self, ErroCaptura> {
        let arq_sis = dir_tmp.join(format!("parte_{indice:03}_sis.wav"));
        let arq_mic = dir_tmp.join(format!("parte_{indice:03}_mic.wav"));

        let proc_sis = Command::new("pw-record")
            .args([
                "-P",
                "{ stream.capture.sink=true }",
                "--rate",
                "16000",
                "--channels",
                "1",
                "--format",
                "s16",
            ])
            .arg(&arq_sis)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .map_err(|e| {
                if e.kind() == io::ErrorKind::NotFound {
                    ErroCaptura::PwRecordAusente
                } else {
                    ErroCaptura::InicioProcesso(e.to_string())
                }
            })?;

        let mut cmd_mic = Command::new("pw-record");
        if let Some(mic) = alvo_mic {
            cmd_mic.args(["--target", mic]);
        }
        let proc_mic = cmd_mic
            .args(["--rate", "16000", "--channels", "1", "--format", "s16"])
            .arg(&arq_mic)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .map_err(|e| ErroCaptura::InicioProcesso(e.to_string()))?;

        Ok(Self {
            proc_sis,
            proc_mic,
            arq_sis,
            arq_mic,
        })
    }

    fn encerrar(mut self) -> (PathBuf, PathBuf) {
        #[cfg(unix)]
        {
            enviar_sigint(&self.proc_sis);
            enviar_sigint(&self.proc_mic);
        }
        #[cfg(not(unix))]
        {
            let _ = self.proc_sis.kill();
            let _ = self.proc_mic.kill();
        }
        let _ = self.proc_sis.wait();
        let _ = self.proc_mic.wait();
        (self.arq_sis, self.arq_mic)
    }

    fn processos_ativos(&mut self) -> bool {
        self.proc_sis.try_wait().ok().flatten().is_none()
            && self.proc_mic.try_wait().ok().flatten().is_none()
    }
}

#[cfg(unix)]
fn enviar_sigint(child: &Child) {
    let pid = child.id().to_string();
    let _ = Command::new("kill").args(["-INT", &pid]).status();
}

/// Grava sistema + microfone com pausa/retomada interativa (`p` pausa/retoma, `q` encerra)
/// e consolida tudo em um único WAV estéreo sincronizado (L=Sistema, R=Mic).
pub fn gravar_com_pausa_interativa(
    destino_wav_estereo: &Path,
    alvo_mic: Option<&str>,
) -> Result<Duration, ErroCaptura> {
    let dir_pai = destino_wav_estereo
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    fs::create_dir_all(dir_pai)?;

    let dir_tmp = dir_pai.join(format!(".camarata_tmp_{}", std::process::id()));
    fs::create_dir_all(&dir_tmp)?;

    let origem_mic = alvo_mic.unwrap_or("microfone padrao do PipeWire");
    eprintln!(
        "camaraTa gravar — Sistema + {origem_mic}\r\nControles: [p] pausar/retomar | [q] encerrar e processar | [Ctrl+C] encerrar"
    );

    let _guarda = GuardaRawMode::ativar()?;
    let mut partes_gravadas: Vec<(PathBuf, PathBuf)> = Vec::new();
    let mut indice_parte = 0usize;
    let mut gravacao_ativa = Some(ParGravacao::iniciar(&dir_tmp, indice_parte, alvo_mic)?);
    let mut inicio_bloco = Instant::now();
    let mut tempo_acumulado = Duration::ZERO;
    let mut pausado = false;

    loop {
        let tempo_exibir = if pausado {
            tempo_acumulado
        } else {
            tempo_acumulado + inicio_bloco.elapsed()
        };
        let segs = tempo_exibir.as_secs();
        let estado = if pausado { "PAUSADO " } else { "GRAVANDO" };
        eprint!(
            "\r[{estado}] {:02}:{:02}:{:02} | partes: {} | [p] pausar/retomar  [q] finalizar   ",
            segs / 3600,
            (segs % 3600) / 60,
            segs % 60,
            partes_gravadas.len() + usize::from(!pausado)
        );
        let _ = io::stderr().flush();

        if let Some(ativo) = gravacao_ativa.as_mut() {
            if !ativo.processos_ativos() {
                eprint!("\r\nAviso: processo pw-record encerrou inesperadamente.\r\n");
                break;
            }
        }

        if event::poll(Duration::from_millis(200))? {
            if let Event::Key(key) = event::read()? {
                let ctrl_c =
                    key.code == KeyCode::Char('c') && key.modifiers.contains(KeyModifiers::CONTROL);
                if ctrl_c || matches!(key.code, KeyCode::Char('q') | KeyCode::Char('Q')) {
                    if !pausado {
                        tempo_acumulado += inicio_bloco.elapsed();
                    }
                    eprint!("\r\nEncerrando gravacao e consolidando WAV estereo...\r\n");
                    break;
                }
                if matches!(key.code, KeyCode::Char('p') | KeyCode::Char('P')) {
                    if !pausado {
                        if let Some(ativo) = gravacao_ativa.take() {
                            tempo_acumulado += inicio_bloco.elapsed();
                            partes_gravadas.push(ativo.encerrar());
                        }
                        pausado = true;
                        eprint!("\r\n-- Gravacao pausada. Pressione [p] para retomar ou [q] para finalizar. --\r\n");
                    } else {
                        indice_parte += 1;
                        gravacao_ativa =
                            Some(ParGravacao::iniciar(&dir_tmp, indice_parte, alvo_mic)?);
                        inicio_bloco = Instant::now();
                        pausado = false;
                        eprint!("\r\n-- Gravacao retomada. --\r\n");
                    }
                }
            }
        }
    }

    if let Some(ativo) = gravacao_ativa.take() {
        partes_gravadas.push(ativo.encerrar());
    }
    drop(_guarda);

    // Consolida todas as partes em um único WAV estéreo sincronizado (L=Sistema, R=Mic)
    let mut sis_total: Vec<f32> = Vec::new();
    let mut mic_total: Vec<f32> = Vec::new();
    for (p_sis, p_mic) in &partes_gravadas {
        let mut s = if p_sis.exists() && p_sis.metadata().is_ok_and(|m| m.len() > 44) {
            ler_wav_mono_16k(p_sis).map_err(|e| ErroCaptura::Consolidacao(e.to_string()))?
        } else {
            Vec::new()
        };
        let mut m = if p_mic.exists() && p_mic.metadata().is_ok_and(|m| m.len() > 44) {
            ler_wav_mono_16k(p_mic).map_err(|e| ErroCaptura::Consolidacao(e.to_string()))?
        } else {
            Vec::new()
        };
        let max_len = s.len().max(m.len());
        s.resize(max_len, 0.0);
        m.resize(max_len, 0.0);
        sis_total.extend_from_slice(&s);
        mic_total.extend_from_slice(&m);
    }

    let resultado = salvar_wav_estereo_16k(destino_wav_estereo, &sis_total, &mic_total)
        .map_err(|e| ErroCaptura::Consolidacao(e.to_string()));
    let _ = fs::remove_dir_all(&dir_tmp);
    resultado?;

    Ok(tempo_acumulado)
}
