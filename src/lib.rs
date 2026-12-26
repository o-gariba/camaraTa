//! Biblioteca principal do `camaraTa`.
//!
//! Organizada em Arquitetura Hexagonal com nomenclatura em português brasileiro:
//! - [`nucleo`]: domínio puro, portas, pós-processamento temporal e revisão guiada.
//! - [`adaptadores`]: áudio/DSP, Silero VAD, `whisper.cpp`, diarização ONNX e saída.
//! - [`infra`]: configuração 12-Factor, diagnóstico de hardware e gestão de modelos.
//! - [`cli`]: interface de linha de comando.

pub mod adaptadores;
pub mod cli;
pub mod infra;
pub mod nucleo;
