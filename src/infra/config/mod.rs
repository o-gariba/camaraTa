//! Configuração 12-Factor para CLI local com diretórios XDG/AppData e permissões restritas.
//!
//! Precedência:
//! 1. Flags de CLI (aplicadas pelo chamador)
//! 2. Variáveis de ambiente (`CAMARATA_*`)
//! 3. Arquivo local `config.toml` (permissão `0600` no Unix)
//! 4. Valores padrão seguros (`offline-first`)

use std::env;
use std::fs;
use std::path::{Path, PathBuf};

use directories::ProjectDirs;
use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Erros de carregamento ou persistência de configuração.
#[derive(Debug, Error)]
pub enum ErroConfig {
    #[error("nao foi possivel determinar os diretorios XDG/AppData do usuario")]
    DiretoriosIndisponiveis,
    #[error("falha de leitura/escrita em {caminho}: {origem}")]
    Io {
        caminho: PathBuf,
        #[source]
        origem: std::io::Error,
    },
    #[error("arquivo de configuracao TOML invalido em {caminho}: {origem}")]
    TomlInvalido {
        caminho: PathBuf,
        #[source]
        origem: toml::de::Error,
    },
}

/// Caminhos padronizados (XDG no Linux, AppData no Windows).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CaminhosApp {
    pub diretorio_config: PathBuf,
    pub arquivo_config: PathBuf,
    pub diretorio_dados: PathBuf,
    pub diretorio_sessoes: PathBuf,
    pub diretorio_cache: PathBuf,
    pub diretorio_modelos: PathBuf,
}

impl CaminhosApp {
    /// Resolve os caminhos canônicos do `camaraTa` no sistema operacional atual.
    pub fn descobrir() -> Result<Self, ErroConfig> {
        let proj = ProjectDirs::from("org", "camaraTa", "camaraTa")
            .ok_or(ErroConfig::DiretoriosIndisponiveis)?;
        Ok(Self::a_partir_de(
            proj.config_dir().to_path_buf(),
            proj.data_local_dir().to_path_buf(),
            proj.cache_dir().to_path_buf(),
        ))
    }

    /// Constrói caminhos a partir de bases explícitas (útil em testes e overrides).
    pub fn a_partir_de(config: PathBuf, dados: PathBuf, cache: PathBuf) -> Self {
        Self {
            arquivo_config: config.join("config.toml"),
            diretorio_config: config,
            diretorio_sessoes: dados.join("sessoes"),
            diretorio_dados: dados,
            diretorio_modelos: cache.join("modelos"),
            diretorio_cache: cache,
        }
    }

    /// Garante a criação dos diretórios locais aplicando permissão restrita `0700` no Unix.
    pub fn garantir_diretorios_seguros(&self) -> Result<(), ErroConfig> {
        for dir in [
            &self.diretorio_config,
            &self.diretorio_dados,
            &self.diretorio_sessoes,
            &self.diretorio_cache,
            &self.diretorio_modelos,
        ] {
            fs::create_dir_all(dir).map_err(|origem| ErroConfig::Io {
                caminho: dir.clone(),
                origem,
            })?;
            aplicar_permissao_diretorio_privado(dir)?;
        }
        Ok(())
    }
}

/// Configuração geral do `camaraTa` (sem segredos em texto plano).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct ConfiguracaoApp {
    pub idioma_padrao: String,
    pub modo_offline_estrito: bool,
    pub audio_efemero: bool,
    pub nivel_sintese_padrao: String,
    pub microfone_padrao: Option<String>,
    pub modelo_whisper: String,
}

impl Default for ConfiguracaoApp {
    fn default() -> Self {
        Self {
            idioma_padrao: "pt".to_string(),
            modo_offline_estrito: true,
            audio_efemero: false,
            nivel_sintese_padrao: "extrativo_local".to_string(),
            microfone_padrao: None,
            modelo_whisper: "large-v3-turbo-q5_0".to_string(),
        }
    }
}

impl ConfiguracaoApp {
    /// Carrega a configuração aplicando precedência: `Env > config.toml > Default`.
    pub fn carregar(arquivo_config: &Path) -> Result<Self, ErroConfig> {
        Self::carregar_com_env(arquivo_config, |chave| env::var(chave).ok())
    }

    /// Versão testável que recebe um leitor de variáveis de ambiente.
    pub fn carregar_com_env<F>(arquivo_config: &Path, ler_env: F) -> Result<Self, ErroConfig>
    where
        F: Fn(&str) -> Option<String>,
    {
        let mut cfg = if arquivo_config.exists() {
            let conteudo = fs::read_to_string(arquivo_config).map_err(|origem| ErroConfig::Io {
                caminho: arquivo_config.to_path_buf(),
                origem,
            })?;
            toml::from_str::<Self>(&conteudo).map_err(|origem| ErroConfig::TomlInvalido {
                caminho: arquivo_config.to_path_buf(),
                origem,
            })?
        } else {
            Self::default()
        };

        if let Some(idioma) = ler_env("CAMARATA_IDIOMA") {
            if !idioma.trim().is_empty() {
                cfg.idioma_padrao = idioma.trim().to_string();
            }
        }
        if let Some(offline) = ler_env("CAMARATA_OFFLINE_ESTRITO") {
            if let Some(val) = interpretar_bool(&offline) {
                cfg.modo_offline_estrito = val;
            }
        }
        if let Some(efemero) = ler_env("CAMARATA_AUDIO_EFEMERO") {
            if let Some(val) = interpretar_bool(&efemero) {
                cfg.audio_efemero = val;
            }
        }
        if let Some(modelo) = ler_env("CAMARATA_MODELO_WHISPER") {
            if !modelo.trim().is_empty() {
                cfg.modelo_whisper = modelo.trim().to_string();
            }
        }
        if let Some(mic) = ler_env("CAMARATA_MICROFONE") {
            let limpo = mic.trim();
            if !limpo.is_empty() {
                cfg.microfone_padrao = Some(limpo.to_string());
            }
        }

        Ok(cfg)
    }

    /// Salva `config.toml` de forma atômica (arquivo temporário + rename) com permissão `0600`.
    pub fn salvar_atomico(&self, arquivo_config: &Path) -> Result<(), ErroConfig> {
        if let Some(pai) = arquivo_config.parent() {
            fs::create_dir_all(pai).map_err(|origem| ErroConfig::Io {
                caminho: pai.to_path_buf(),
                origem,
            })?;
            aplicar_permissao_diretorio_privado(pai)?;
        }

        let conteudo = toml::to_string_pretty(self).expect("ConfiguracaoApp e sempre serializavel");
        let temporario = arquivo_config.with_extension("toml.tmp");
        fs::write(&temporario, conteudo).map_err(|origem| ErroConfig::Io {
            caminho: temporario.clone(),
            origem,
        })?;
        aplicar_permissao_arquivo_privado(&temporario)?;

        fs::rename(&temporario, arquivo_config).map_err(|origem| ErroConfig::Io {
            caminho: arquivo_config.to_path_buf(),
            origem,
        })?;
        Ok(())
    }
}

fn interpretar_bool(valor: &str) -> Option<bool> {
    match valor.trim().to_ascii_lowercase().as_str() {
        "1" | "true" | "sim" | "yes" | "on" => Some(true),
        "0" | "false" | "nao" | "não" | "no" | "off" => Some(false),
        _ => None,
    }
}

#[cfg(unix)]
fn aplicar_permissao_diretorio_privado(caminho: &Path) -> Result<(), ErroConfig> {
    use std::os::unix::fs::PermissionsExt;
    fs::set_permissions(caminho, fs::Permissions::from_mode(0o700)).map_err(|origem| {
        ErroConfig::Io {
            caminho: caminho.to_path_buf(),
            origem,
        }
    })
}

#[cfg(not(unix))]
fn aplicar_permissao_diretorio_privado(_caminho: &Path) -> Result<(), ErroConfig> {
    Ok(())
}

#[cfg(unix)]
fn aplicar_permissao_arquivo_privado(caminho: &Path) -> Result<(), ErroConfig> {
    use std::os::unix::fs::PermissionsExt;
    fs::set_permissions(caminho, fs::Permissions::from_mode(0o600)).map_err(|origem| {
        ErroConfig::Io {
            caminho: caminho.to_path_buf(),
            origem,
        }
    })
}

#[cfg(not(unix))]
fn aplicar_permissao_arquivo_privado(_caminho: &Path) -> Result<(), ErroConfig> {
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;
    use tempfile::tempdir;

    use super::*;

    #[test]
    fn aplica_precedencia_env_sobre_arquivo_e_default() {
        let dir = tempdir().expect("tempdir");
        let arquivo = dir.path().join("config.toml");

        let cfg_arquivo = ConfiguracaoApp {
            idioma_padrao: "en".to_string(),
            modo_offline_estrito: true,
            audio_efemero: true,
            modelo_whisper: "medium-q5_0".to_string(),
            ..ConfiguracaoApp::default()
        };
        cfg_arquivo.salvar_atomico(&arquivo).expect("salvar config");

        let mut env_simulado = HashMap::new();
        env_simulado.insert("CAMARATA_IDIOMA", "pt");
        env_simulado.insert("CAMARATA_AUDIO_EFEMERO", "nao");

        let carregada = ConfiguracaoApp::carregar_com_env(&arquivo, |k| {
            env_simulado.get(k).map(|v| (*v).to_string())
        })
        .expect("carregar config");

        assert_eq!(carregada.idioma_padrao, "pt");
        assert!(!carregada.audio_efemero);
        assert_eq!(carregada.modelo_whisper, "medium-q5_0");
        assert!(carregada.modo_offline_estrito);
    }

    #[cfg(unix)]
    #[test]
    fn garante_permissoes_restritas_0700_e_0600_no_unix() {
        use std::os::unix::fs::PermissionsExt;

        let dir = tempdir().expect("tempdir");
        let caminhos = CaminhosApp::a_partir_de(
            dir.path().join("cfg"),
            dir.path().join("dados"),
            dir.path().join("cache"),
        );
        caminhos
            .garantir_diretorios_seguros()
            .expect("criar diretorios");

        let modo_dir = fs::metadata(&caminhos.diretorio_config)
            .expect("meta dir")
            .permissions()
            .mode()
            & 0o777;
        assert_eq!(modo_dir, 0o700);

        ConfiguracaoApp::default()
            .salvar_atomico(&caminhos.arquivo_config)
            .expect("salvar arquivo");
        let modo_arq = fs::metadata(&caminhos.arquivo_config)
            .expect("meta arq")
            .permissions()
            .mode()
            & 0o777;
        assert_eq!(modo_arq, 0o600);
    }
}
