//! Subcomando `camaraTa revisar`:
//! sessão interativa de perguntas e respostas com o operador (exibindo primeiro o total
//! de dúvidas encontradas e permitindo escolher qualquer número entre `0` e o total, com
//! padrão `10` ou `todas`), atualizando `ata.md`, `sessao.json`, `vocabulario_aprendido.json`
//! e `assinaturas_voz.json` sem reprocessar o áudio.

use std::io::{self, Write};
use std::path::PathBuf;
use std::process::ExitCode;

use crate::adaptadores::saida::{
    carregar_sessao_json, formatar_timestamp, renderizar_markdown, salvar_markdown,
    salvar_sessao_json,
};
use crate::infra::config::CaminhosApp;
use crate::nucleo::pos_processamento::RegistroAssinaturasVoz;
use crate::nucleo::revisao::{
    interpretar_quantidade_perguntas, levantar_duvidas, renomear_participante_na_sessao,
    substituir_termo_na_sessao, TipoDuvida, VocabularioAprendido, PADRAO_PERGUNTAS_REVISAO,
};

pub struct OpcoesRevisaoCli {
    pub sessao_json: PathBuf,
    pub saida_md: Option<PathBuf>,
    pub max_perguntas: Option<usize>,
    pub todas: bool,
}

pub fn executar(opcoes: OpcoesRevisaoCli) -> ExitCode {
    match executar_interno(opcoes) {
        Ok(()) => ExitCode::SUCCESS,
        Err(msg) => {
            eprintln!("Erro na revisao: {msg}");
            ExitCode::from(1)
        }
    }
}

fn executar_interno(opcoes: OpcoesRevisaoCli) -> Result<(), String> {
    let caminhos = CaminhosApp::descobrir().map_err(|e| e.to_string())?;
    caminhos
        .garantir_diretorios_seguros()
        .map_err(|e| e.to_string())?;

    let mut sessao = carregar_sessao_json(&opcoes.sessao_json).map_err(|e| e.to_string())?;
    let arq_vocab = caminhos.diretorio_dados.join("vocabulario_aprendido.json");
    let arq_assinaturas = caminhos.diretorio_dados.join("assinaturas_voz.json");

    let mut vocabulario = VocabularioAprendido::carregar(&arq_vocab).unwrap_or_default();
    let mut registro_voz = RegistroAssinaturasVoz::carregar(&arq_assinaturas).unwrap_or_default();

    let duvidas = levantar_duvidas(&sessao, &vocabulario);
    let total = duvidas.len();
    if total == 0 {
        println!("Nenhuma duvida relevante encontrada nesta sessao!");
        return Ok(());
    }

    let qtd_locutores = duvidas
        .iter()
        .filter(|d| matches!(d.tipo, TipoDuvida::LocutorAnonimo { .. }))
        .count();
    let qtd_termos = total - qtd_locutores;

    println!("camaraTa — Revisao Interativa Guiada");
    println!("====================================");
    println!(
        "Foram encontradas {total} duvida(s) ({qtd_locutores} locutor(es) sem nome + {qtd_termos} termo(s) incerto(s))."
    );

    let limite = if opcoes.todas {
        total
    } else if let Some(n) = opcoes.max_perguntas {
        n.min(total)
    } else {
        perguntar_quantidade(total)?
    };

    if limite == 0 {
        println!("Revisao ignorada pelo operador (0 perguntas).");
        return Ok(());
    }

    let mut alteracoes = 0usize;
    let mut vocab_alterado = false;
    let mut voz_alterada = false;

    for (idx, pergunta) in duvidas.iter().take(limite).enumerate() {
        println!();
        let ts = formatar_timestamp(pergunta.instante_seg);
        match &pergunta.tipo {
            TipoDuvida::LocutorAnonimo {
                locutor_id,
                tempo_fala_seg,
            } => {
                println!(
                    "[Pergunta {}/{limite} — Locutor sem nome | tempo de fala: {}]",
                    idx + 1,
                    formatar_timestamp(*tempo_fala_seg)
                );
                println!("  [{ts}] {locutor_id}: \"{}\"", pergunta.trecho_contexto);
                let resp = ler_linha("  Quem falou este trecho? (Enter = pular, 's' = sair): ")?;
                if resp.eq_ignore_ascii_case("s") {
                    break;
                }
                if !resp.is_empty() {
                    renomear_participante_na_sessao(&mut sessao, locutor_id, &resp);
                    vocabulario.registrar_termo_conhecido(&resp);
                    vocab_alterado = true;
                    alteracoes += 1;

                    // Se houver embedding centróide, registra assinatura de voz para futuras chamadas
                    if let Some(emb) = sessao
                        .participantes
                        .iter()
                        .find(|p| p.locutor_id == *locutor_id)
                        .and_then(|p| p.embedding_centroide.clone())
                    {
                        registro_voz.registrar_ou_atualizar(&resp, &emb);
                        voz_alterada = true;
                        println!(
                            "  -> '{locutor_id}' renomeado para '{resp}' e assinatura de voz atualizada."
                        );
                    } else {
                        println!("  -> '{locutor_id}' renomeado para '{resp}'.");
                    }
                }
            }
            TipoDuvida::TermoIncerto {
                termo_original,
                ocorrencias,
                confianca_media,
            } => {
                println!(
                    "[Pergunta {}/{limite} — Termo incerto: '{termo_original}' | confianca {:.0}% | {} ocorrencia(s)]",
                    idx + 1,
                    confianca_media * 100.0,
                    ocorrencias
                );
                println!(
                    "  [{ts}] {}: \"{}\"",
                    pergunta.locutor_contexto, pergunta.trecho_contexto
                );
                let resp = ler_linha(
                    "  O que foi dito / como escrever? (Enter = manter, '=' = confirmar correto, 's' = sair): ",
                )?;
                if resp.eq_ignore_ascii_case("s") {
                    break;
                }
                if resp == "=" {
                    vocabulario.registrar_termo_conhecido(termo_original);
                    vocab_alterado = true;
                    println!("  -> '{termo_original}' marcado como correto no vocabulario local.");
                } else if !resp.is_empty() {
                    let qtd = substituir_termo_na_sessao(&mut sessao, termo_original, &resp);
                    vocabulario.registrar_correcao(termo_original, &resp);
                    vocab_alterado = true;
                    alteracoes += 1;
                    println!(
                        "  -> Corrigido para '{resp}' em {qtd} ocorrencia(s) e salvo no vocabulario local."
                    );
                }
            }
        }
    }

    if vocab_alterado {
        vocabulario
            .salvar_atomico(&arq_vocab)
            .map_err(|e| e.to_string())?;
    }
    if voz_alterada {
        registro_voz
            .salvar_atomico(&arq_assinaturas)
            .map_err(|e| e.to_string())?;
    }

    if alteracoes > 0 {
        let md_path = opcoes
            .saida_md
            .unwrap_or_else(|| opcoes.sessao_json.with_extension("md"));
        let titulo = md_path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or(&sessao.id)
            .to_string();

        salvar_sessao_json(&sessao, &opcoes.sessao_json).map_err(|e| e.to_string())?;
        let md = renderizar_markdown(&sessao, &titulo);
        salvar_markdown(&md, &md_path).map_err(|e| e.to_string())?;
        println!();
        println!(
            "Revisao concluida ({alteracoes} ajuste(s)): {} atualizado sem reprocessar o audio!",
            md_path.display()
        );
    } else {
        println!();
        println!("Revisao encerrada sem alteracoes na ata.");
    }

    Ok(())
}

fn perguntar_quantidade(total: usize) -> Result<usize, String> {
    let padrao = total.min(PADRAO_PERGUNTAS_REVISAO);
    loop {
        let prompt = format!(
            "Quantas perguntas deseja responder? [Enter = {padrao} (padrao), 't' = todas ({total}), ou 0..{total}]: "
        );
        let entrada = ler_linha(&prompt)?;
        if let Some(n) = interpretar_quantidade_perguntas(&entrada, total) {
            return Ok(n);
        }
        println!("Valor invalido. Informe um numero entre 0 e {total}, 't' para todas ou Enter.");
    }
}

fn ler_linha(prompt: &str) -> Result<String, String> {
    print!("{prompt}");
    io::stdout().flush().map_err(|e| e.to_string())?;
    let mut buf = String::new();
    io::stdin().read_line(&mut buf).map_err(|e| e.to_string())?;
    Ok(buf.trim().to_string())
}
