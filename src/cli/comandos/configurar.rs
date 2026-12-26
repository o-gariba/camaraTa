//! Subcomando `camaraTa configurar` (alias `setup`):
//! cria diretórios XDG `0700`, baixa/valida os 4 modelos livres com SHA-256 e salva `config.toml`.

use std::process::ExitCode;

use crate::infra::config::{CaminhosApp, ConfiguracaoApp};
use crate::infra::modelos::{garantir_modelo, TODOS_MODELOS_PADRAO};

pub fn executar(forcar_redownload: bool) -> ExitCode {
    let caminhos = match CaminhosApp::descobrir() {
        Ok(c) => c,
        Err(e) => {
            eprintln!("Erro ao resolver caminhos XDG: {e}");
            return ExitCode::from(1);
        }
    };

    if let Err(e) = caminhos.garantir_diretorios_seguros() {
        eprintln!("Erro ao criar diretorios seguros: {e}");
        return ExitCode::from(1);
    }

    println!("camaraTa — Configuracao Local (100% Software Livre, sem HF_TOKEN)");
    println!(
        "Diretorio de modelos: {}",
        caminhos.diretorio_modelos.display()
    );
    println!();

    for spec in TODOS_MODELOS_PADRAO {
        if let Err(e) = garantir_modelo(spec, &caminhos.diretorio_modelos, forcar_redownload) {
            eprintln!("Erro ao preparar modelo '{}': {e}", spec.id);
            return ExitCode::from(1);
        }
    }

    if !caminhos.arquivo_config.exists() {
        let cfg = ConfiguracaoApp::default();
        if let Err(e) = cfg.salvar_atomico(&caminhos.arquivo_config) {
            eprintln!("Erro ao salvar configuracao inicial: {e}");
            return ExitCode::from(1);
        }
        println!(
            "Configuracao inicial criada (0600): {}",
            caminhos.arquivo_config.display()
        );
    }

    println!();
    println!("Configuracao concluida! Voce ja pode executar 'camaraTa processar <audio.wav>' ou 'camaraTa gravar'.");
    ExitCode::SUCCESS
}
