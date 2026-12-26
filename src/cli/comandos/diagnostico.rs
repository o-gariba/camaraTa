//! Subcomando `camaraTa diagnostico` (alias `doctor`).

use std::process::ExitCode;

use tracing::info;

use crate::infra::config::CaminhosApp;
use crate::infra::diagnostico::{executar_diagnostico, RelatorioDiagnostico, StatusVerificacao};

/// Executa o diagnóstico e imprime em formato humano ou JSON no `stdout`.
pub fn executar(saida_json: bool) -> ExitCode {
    let caminhos = CaminhosApp::descobrir().ok();
    info!("iniciando sondagem local de hardware e audio");
    let relatorio = executar_diagnostico(caminhos.as_ref());

    if saida_json {
        match serde_json::to_string_pretty(&relatorio) {
            Ok(json) => println!("{json}"),
            Err(erro) => {
                eprintln!("Erro ao serializar relatorio JSON: {erro}");
                return ExitCode::from(1);
            }
        }
    } else {
        imprimir_relatorio_humano(&relatorio);
    }

    if relatorio.pronto_para_configurar {
        ExitCode::SUCCESS
    } else {
        ExitCode::from(2)
    }
}

fn imprimir_relatorio_humano(rel: &RelatorioDiagnostico) {
    println!("camaraTa — Diagnostico do Ambiente Local");
    println!("========================================");
    println!(
        "Sistema : {} {} (kernel {}, {})",
        rel.sistema.nome_distro,
        rel.sistema.versao_so,
        rel.sistema.versao_kernel,
        rel.sistema.arquitetura
    );
    println!();
    println!("Verificacoes:");

    for item in &rel.verificacoes {
        let selo = match item.status {
            StatusVerificacao::Ok => "[OK]   ",
            StatusVerificacao::Aviso => "[AVISO]",
            StatusVerificacao::Falha => "[FALHA]",
        };
        println!(
            "  {selo} {:<18} {}",
            format!("{}:", item.categoria),
            item.resumo
        );
        if let Some(acao) = &item.acao_sugerida {
            println!("          -> {acao}");
        }
    }

    if !rel.audio.dispositivos_entrada.is_empty() || !rel.audio.dispositivos_saida.is_empty() {
        println!();
        println!("Dispositivos de Audio Detectados:");
        for disp in &rel.audio.dispositivos_entrada {
            let marca = if disp.padrao { " (padrao)" } else { "" };
            println!("  [MIC]   #{} {}{}", disp.id, disp.nome, marca);
        }
        for disp in &rel.audio.dispositivos_saida {
            let marca = if disp.padrao { " (padrao)" } else { "" };
            println!("  [SAIDA] #{} {}{}", disp.id, disp.nome, marca);
        }
    }

    println!();
    println!("Perfil Recomendado para 'camaraTa configurar':");
    println!("  Perfil       : {:?}", rel.recomendacao.perfil);
    println!("  Backend ASR  : {}", rel.recomendacao.backend_asr);
    println!(
        "  Whisper      : {}",
        rel.recomendacao.modelo_whisper_sugerido
    );
    println!("  Diarizacao   : {}", rel.recomendacao.diarizacao_sugerida);
    println!("  Sintese      : {}", rel.recomendacao.sintese_padrao);
    println!(
        "  SLM Local    : {}",
        if rel.recomendacao.suporta_slm_local {
            "Viavel (opcional na V4)"
        } else {
            "Nao recomendado (use Nivel 1 extrativo)"
        }
    );
    println!("  Motivo       : {}", rel.recomendacao.justificativa);
    println!();

    if rel.pronto_para_configurar {
        println!("Resultado: ambiente pronto para os proximos passos do camaraTa.");
    } else {
        println!("Resultado: foram encontradas falhas criticas. Resolva os itens [FALHA] acima antes de prosseguir.");
    }
}
