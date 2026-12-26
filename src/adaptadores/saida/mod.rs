//! Adaptadores de saída: renderização de ata Markdown e persistência atômica de `sessao.json`.

use std::collections::HashMap;
use std::fs;
use std::path::Path;

use crate::nucleo::dominio::Sessao;

/// Formata segundos em `HH:MM:SS`.
pub fn formatar_timestamp(segundos: f64) -> String {
    let total = segundos.max(0.0).floor() as u64;
    let h = total / 3600;
    let m = (total % 3600) / 60;
    let s = total % 60;
    format!("{h:02}:{m:02}:{s:02}")
}

/// Renderiza a transcrição estruturada em Markdown legível, aplicando nomes resolvidos
/// dos participantes e agrupando falas consecutivas do mesmo locutor.
pub fn renderizar_markdown(sessao: &Sessao, titulo: &str) -> String {
    let nomes: HashMap<&str, &str> = sessao
        .participantes
        .iter()
        .filter_map(|p| {
            p.nome_exibicao
                .as_deref()
                .map(|n| (p.locutor_id.as_str(), n))
        })
        .collect();

    let mut ordenados = sessao.segmentos.clone();
    ordenados.sort_by(|a, b| {
        a.inicio_seg
            .total_cmp(&b.inicio_seg)
            .then_with(|| a.fim_seg.total_cmp(&b.fim_seg))
    });

    let mut blocos: Vec<(f64, String, Vec<String>)> = Vec::new();
    for seg in ordenados {
        let texto = seg.texto.trim();
        if texto.is_empty() {
            continue;
        }
        let rotulo = nomes
            .get(seg.locutor_id.as_str())
            .copied()
            .unwrap_or(seg.locutor_id.as_str())
            .to_string();

        if let Some(ultimo) = blocos.last_mut() {
            if ultimo.1 == rotulo {
                ultimo.2.push(texto.to_string());
                continue;
            }
        }
        blocos.push((seg.inicio_seg, rotulo, vec![texto.to_string()]));
    }

    let mut linhas = vec![format!("# Transcrição — {titulo}"), String::new()];

    if !sessao.participantes.is_empty() {
        linhas.push("## Participantes".to_string());
        linhas.push(String::new());
        for p in &sessao.participantes {
            let nome = match p.nome_exibicao.as_deref() {
                Some(n) if n != p.locutor_id => format!("{n} ({})", p.locutor_id),
                Some(n) => n.to_string(),
                None => p.locutor_id.clone(),
            };
            linhas.push(format!(
                "- **{nome}** — tempo de fala: `{}`",
                formatar_timestamp(p.tempo_fala_seg)
            ));
        }
        linhas.push(String::new());
        linhas.push("## Transcrição".to_string());
        linhas.push(String::new());
    }

    for (inicio, locutor, textos) in blocos {
        linhas.push(format!("**`[{}]` {locutor}:**", formatar_timestamp(inicio)));
        linhas.push(textos.join(" "));
        linhas.push(String::new());
    }

    linhas.join("\n")
}

/// Salva `sessao.json` atomicamente com permissão `0600` no Unix.
pub fn salvar_sessao_json(sessao: &Sessao, destino: &Path) -> Result<(), std::io::Error> {
    if let Some(pai) = destino.parent() {
        if !pai.as_os_str().is_empty() {
            fs::create_dir_all(pai)?;
        }
    }
    let json = serde_json::to_string_pretty(sessao)
        .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
    let tmp = destino.with_extension("json.tmp");
    fs::write(&tmp, json)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = fs::set_permissions(&tmp, fs::Permissions::from_mode(0o600));
    }
    fs::rename(&tmp, destino)?;
    Ok(())
}

/// Carrega uma sessão previamente exportada em JSON.
pub fn carregar_sessao_json(caminho: &Path) -> Result<Sessao, std::io::Error> {
    let conteudo = fs::read_to_string(caminho)?;
    serde_json::from_str(&conteudo)
        .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))
}

/// Salva a ata Markdown atomicamente com permissão `0600` no Unix.
pub fn salvar_markdown(conteudo: &str, destino: &Path) -> Result<(), std::io::Error> {
    if let Some(pai) = destino.parent() {
        if !pai.as_os_str().is_empty() {
            fs::create_dir_all(pai)?;
        }
    }
    let tmp = destino.with_extension("md.tmp");
    fs::write(&tmp, conteudo)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = fs::set_permissions(&tmp, fs::Permissions::from_mode(0o600));
    }
    fs::rename(&tmp, destino)?;
    Ok(())
}
