//! Biblioteca principal do `camaraTa`.
//!
//! Organizada em Arquitetura Hexagonal com nomenclatura em português brasileiro:
//! - [`nucleo`]: domínio puro e portas (traits) desacopladas de I/O e SO.
//! - [`infra`]: configuração 12-Factor, diagnóstico de hardware e segurança local.
//! - [`cli`]: interface de linha de comando.

pub mod cli;
pub mod infra;
pub mod nucleo;
