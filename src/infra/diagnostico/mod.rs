//! Motor de diagnóstico local (`camaraTa diagnostico`) para avaliar o hardware
//! e o subsistema de áudio antes do comando `configurar`.

use std::path::Path;
use std::process::Command;

use serde::{Deserialize, Serialize};
use sysinfo::{Disks, System};

use crate::infra::config::CaminhosApp;
use crate::nucleo::dominio::{PerfilHardware, RecomendacaoPerfil};
use crate::nucleo::portas::{DirecaoAudio, DispositivoAudio};

/// Severidade de cada item checado no diagnóstico.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StatusVerificacao {
    Ok,
    Aviso,
    Falha,
}

/// Item individual do checklist exibido ao usuário.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ItemVerificacao {
    pub categoria: String,
    pub status: StatusVerificacao,
    pub resumo: String,
    pub acao_sugerida: Option<String>,
}

/// Informações do sistema operacional.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct InfoSistema {
    pub sistema_operacional: String,
    pub nome_distro: String,
    pub versao_so: String,
    pub versao_kernel: String,
    pub arquitetura: String,
}

/// Informações da CPU e instruções SIMD relevantes para inferência local.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct InfoCpu {
    pub modelo: String,
    pub nucleos_fisicos: Option<usize>,
    pub threads_logicos: usize,
    pub instrucoes_simd: Vec<String>,
}

/// Informações de memória RAM e swap.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct InfoMemoria {
    pub ram_total_mib: u64,
    pub ram_disponivel_mib: u64,
    pub swap_total_mib: u64,
}

/// Espaço em disco no diretório de cache/modelos XDG.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct InfoArmazenamento {
    pub diretorio_cache: String,
    pub espaco_livre_gib: Option<f64>,
}

/// GPU NVIDIA detectada via `nvidia-smi`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct InfoGpuNvidia {
    pub nome: String,
    pub vram_total_mib: u64,
    pub versao_driver: String,
}

/// Aceleradores de hardware disponíveis (CUDA / Vulkan).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct InfoAceleradores {
    pub gpu_nvidia: Option<InfoGpuNvidia>,
    pub vulkan_disponivel: bool,
}

/// Backend de áudio identificado no sistema operacional.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BackendAudio {
    PipeWire,
    PulseAudio,
    Wasapi,
    Desconhecido,
}

/// Resumo do subsistema de áudio e dispositivos detectados.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct InfoAudio {
    pub backend: BackendAudio,
    pub versao_servidor: Option<String>,
    pub dispositivos_entrada: Vec<DispositivoAudio>,
    pub dispositivos_saida: Vec<DispositivoAudio>,
}

/// Ferramentas externas detectadas no PATH (opcionais ou para build local).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct InfoFerramentas {
    pub pw_record: bool,
    pub wpctl: bool,
    pub ffmpeg: bool,
    pub cmake: bool,
    pub clang: bool,
}

/// Relatório completo emitido por `camaraTa diagnostico`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RelatorioDiagnostico {
    pub sistema: InfoSistema,
    pub cpu: InfoCpu,
    pub memoria: InfoMemoria,
    pub armazenamento: InfoArmazenamento,
    pub aceleradores: InfoAceleradores,
    pub audio: InfoAudio,
    pub ferramentas: InfoFerramentas,
    pub verificacoes: Vec<ItemVerificacao>,
    pub recomendacao: RecomendacaoPerfil,
    pub pronto_para_configurar: bool,
}

/// Executa todas as sondagens locais (100% offline, somente leitura) e monta o relatório.
pub fn executar_diagnostico(caminhos: Option<&CaminhosApp>) -> RelatorioDiagnostico {
    let mut sys = System::new_all();
    sys.refresh_memory();
    sys.refresh_cpu_all();

    let sistema = coletar_info_sistema();
    let cpu = coletar_info_cpu(&sys);
    let memoria = coletar_info_memoria(&sys);
    let dir_cache = caminhos
        .map(|c| c.diretorio_cache.clone())
        .unwrap_or_else(std::env::temp_dir);
    let armazenamento = coletar_info_armazenamento(&dir_cache);
    let aceleradores = coletar_info_aceleradores();
    let audio = coletar_info_audio();
    let ferramentas = coletar_info_ferramentas();

    montar_relatorio(
        sistema,
        cpu,
        memoria,
        armazenamento,
        aceleradores,
        audio,
        ferramentas,
    )
}

/// Monta o relatório final a partir das sondas coletadas (função pura para testes unitários).
pub fn montar_relatorio(
    sistema: InfoSistema,
    cpu: InfoCpu,
    memoria: InfoMemoria,
    armazenamento: InfoArmazenamento,
    aceleradores: InfoAceleradores,
    audio: InfoAudio,
    ferramentas: InfoFerramentas,
) -> RelatorioDiagnostico {
    let recomendacao = classificar_perfil_hardware(&cpu, &memoria, &aceleradores);
    let mut verificacoes = Vec::new();

    // 1. CPU & SIMD
    if cpu.instrucoes_simd.is_empty() {
        verificacoes.push(ItemVerificacao {
            categoria: "CPU".to_string(),
            status: StatusVerificacao::Aviso,
            resumo: format!(
                "{} ({} threads) sem AVX2/NEON detectado; inferencia em CPU sera mais lenta.",
                cpu.modelo, cpu.threads_logicos
            ),
            acao_sugerida: Some("Prefira o modelo Whisper 'base' ou 'small-q5_1'.".to_string()),
        });
    } else {
        verificacoes.push(ItemVerificacao {
            categoria: "CPU".to_string(),
            status: StatusVerificacao::Ok,
            resumo: format!(
                "{} ({} threads, SIMD: {})",
                cpu.modelo,
                cpu.threads_logicos,
                cpu.instrucoes_simd.join(", ")
            ),
            acao_sugerida: None,
        });
    }

    // 2. Memória RAM
    if memoria.ram_total_mib < 3_500 {
        verificacoes.push(ItemVerificacao {
            categoria: "Memoria RAM".to_string(),
            status: StatusVerificacao::Falha,
            resumo: format!(
                "{:.1} GiB totais ({:.1} GiB disponiveis) — abaixo do minimo recomendado de 4 GiB.",
                mib_para_gib(memoria.ram_total_mib),
                mib_para_gib(memoria.ram_disponivel_mib)
            ),
            acao_sugerida: Some(
                "Feche aplicativos pesados ou utilize modelo minimo 'tiny/base'.".to_string(),
            ),
        });
    } else if memoria.ram_disponivel_mib < 2_048 {
        verificacoes.push(ItemVerificacao {
            categoria: "Memoria RAM".to_string(),
            status: StatusVerificacao::Aviso,
            resumo: format!(
                "{:.1} GiB totais, mas apenas {:.1} GiB disponiveis agora.",
                mib_para_gib(memoria.ram_total_mib),
                mib_para_gib(memoria.ram_disponivel_mib)
            ),
            acao_sugerida: Some(
                "Libere memoria antes de processar reunioes longas ou usar SLM local.".to_string(),
            ),
        });
    } else {
        verificacoes.push(ItemVerificacao {
            categoria: "Memoria RAM".to_string(),
            status: StatusVerificacao::Ok,
            resumo: format!(
                "{:.1} GiB totais ({:.1} GiB disponiveis)",
                mib_para_gib(memoria.ram_total_mib),
                mib_para_gib(memoria.ram_disponivel_mib)
            ),
            acao_sugerida: None,
        });
    }

    // 3. Armazenamento
    match armazenamento.espaco_livre_gib {
        Some(livre) if livre < 2.0 => verificacoes.push(ItemVerificacao {
            categoria: "Armazenamento".to_string(),
            status: StatusVerificacao::Falha,
            resumo: format!(
                "Apenas {:.1} GiB livres em {} (minimo recomendado: 2.0 GiB para modelos + WAVs).",
                livre, armazenamento.diretorio_cache
            ),
            acao_sugerida: Some(
                "Libere espaco em disco antes de executar 'camaraTa configurar'.".to_string(),
            ),
        }),
        Some(livre) if livre < 5.0 => verificacoes.push(ItemVerificacao {
            categoria: "Armazenamento".to_string(),
            status: StatusVerificacao::Aviso,
            resumo: format!(
                "{:.1} GiB livres em {} (suficiente para N1, apertado para reunioes longas + SLM).",
                livre, armazenamento.diretorio_cache
            ),
            acao_sugerida: Some(
                "Considere ativar '--audio-efemero' quando gravar reunioes longas.".to_string(),
            ),
        }),
        Some(livre) => verificacoes.push(ItemVerificacao {
            categoria: "Armazenamento".to_string(),
            status: StatusVerificacao::Ok,
            resumo: format!(
                "{:.1} GiB livres em {}",
                livre, armazenamento.diretorio_cache
            ),
            acao_sugerida: None,
        }),
        None => verificacoes.push(ItemVerificacao {
            categoria: "Armazenamento".to_string(),
            status: StatusVerificacao::Aviso,
            resumo: format!(
                "Nao foi possivel medir espaco livre para {}.",
                armazenamento.diretorio_cache
            ),
            acao_sugerida: None,
        }),
    }

    // 4. Aceleradores (GPU)
    if let Some(gpu) = &aceleradores.gpu_nvidia {
        let nota_vram = if gpu.vram_total_mib <= 4_200 {
            " (VRAM enxuta: ideal usar modelos GGML quantizados Q5_0/Q5_1)"
        } else {
            ""
        };
        verificacoes.push(ItemVerificacao {
            categoria: "Aceleracao GPU".to_string(),
            status: StatusVerificacao::Ok,
            resumo: format!(
                "{} ({} MiB VRAM, driver {}){}",
                gpu.nome, gpu.vram_total_mib, gpu.versao_driver, nota_vram
            ),
            acao_sugerida: None,
        });
    } else if aceleradores.vulkan_disponivel {
        verificacoes.push(ItemVerificacao {
            categoria: "Aceleracao GPU".to_string(),
            status: StatusVerificacao::Ok,
            resumo: "Vulkan detectado (permite acelerar whisper.cpp em GPU integrada ou dedicada)."
                .to_string(),
            acao_sugerida: None,
        });
    } else {
        verificacoes.push(ItemVerificacao {
            categoria: "Aceleracao GPU".to_string(),
            status: StatusVerificacao::Aviso,
            resumo: "Nenhuma GPU CUDA/Vulkan detectada; execucao sera 100% em CPU.".to_string(),
            acao_sugerida: None,
        });
    }

    // 5. Subsistema de Áudio
    match audio.backend {
        BackendAudio::PipeWire => {
            let status_audio = if audio.dispositivos_entrada.is_empty()
                || audio.dispositivos_saida.is_empty()
            {
                StatusVerificacao::Aviso
            } else {
                StatusVerificacao::Ok
            };
            verificacoes.push(ItemVerificacao {
                categoria: "Audio".to_string(),
                status: status_audio,
                resumo: format!(
                    "{} ativo ({} entrada(s), {} saida(s) detectadas)",
                    audio
                        .versao_servidor
                        .as_deref()
                        .unwrap_or("PipeWire"),
                    audio.dispositivos_entrada.len(),
                    audio.dispositivos_saida.len()
                ),
                acao_sugerida: if status_audio == StatusVerificacao::Aviso {
                    Some(
                        "Conecte ou habilite um microfone e uma saida de audio antes de gravar."
                            .to_string(),
                    )
                } else {
                    None
                },
            });
        }
        BackendAudio::PulseAudio | BackendAudio::Wasapi => verificacoes.push(ItemVerificacao {
            categoria: "Audio".to_string(),
            status: StatusVerificacao::Ok,
            resumo: format!(
                "Backend {:?} detectado ({} entrada(s), {} saida(s)).",
                audio.backend,
                audio.dispositivos_entrada.len(),
                audio.dispositivos_saida.len()
            ),
            acao_sugerida: None,
        }),
        BackendAudio::Desconhecido => verificacoes.push(ItemVerificacao {
            categoria: "Audio".to_string(),
            status: StatusVerificacao::Aviso,
            resumo: "Servidor de audio (PipeWire/PulseAudio) nao detectado; 'processar' WAV funciona normalmente, mas 'gravar' exigira backend ativo.".to_string(),
            acao_sugerida: Some(
                "No Linux, verifique se PipeWire + WirePlumber estao ativos ('wpctl status')."
                    .to_string(),
            ),
        }),
    }

    // 6. Ferramentas de build local (informativo para desenvolvedores, não bloqueia usuários)
    if !ferramentas.cmake || !ferramentas.clang {
        let mut faltando = Vec::new();
        if !ferramentas.cmake {
            faltando.push("cmake");
        }
        if !ferramentas.clang {
            faltando.push("clang");
        }
        verificacoes.push(ItemVerificacao {
            categoria: "Build local (dev)".to_string(),
            status: StatusVerificacao::Aviso,
            resumo: format!(
                "Ausente(s): {} (necessario apenas para compilar bindings C++ do codigo-fonte na V1b+).",
                faltando.join(", ")
            ),
            acao_sugerida: Some(format!(
                "Se for compilar localmente no Ubuntu/Debian: sudo apt install {}",
                faltando.join(" ")
            )),
        });
    }

    let pronto_para_configurar = !verificacoes
        .iter()
        .any(|item| item.status == StatusVerificacao::Falha);

    RelatorioDiagnostico {
        sistema,
        cpu,
        memoria,
        armazenamento,
        aceleradores,
        audio,
        ferramentas,
        verificacoes,
        recomendacao,
        pronto_para_configurar,
    }
}

/// Classifica de forma pura e determinística o perfil de hardware recomendado.
pub fn classificar_perfil_hardware(
    cpu: &InfoCpu,
    memoria: &InfoMemoria,
    aceleradores: &InfoAceleradores,
) -> RecomendacaoPerfil {
    let tem_avx2_ou_neon = cpu
        .instrucoes_simd
        .iter()
        .any(|f| f == "AVX2" || f == "AVX-512" || f == "NEON");

    if let Some(gpu) = &aceleradores.gpu_nvidia {
        let backend_asr = if aceleradores.vulkan_disponivel {
            "whisper.cpp (Vulkan na GPU NVIDIA)".to_string()
        } else {
            "whisper.cpp (CUDA)".to_string()
        };
        let (modelo_whisper, suporta_slm, justificativa) = if gpu.vram_total_mib >= 6_000 {
            (
                "large-v3-turbo-q5_0".to_string(),
                true,
                format!(
                    "{} com {} MiB VRAM permite large-v3-turbo-q5_0 acelerado em GPU e SLM local quantizado.",
                    gpu.nome, gpu.vram_total_mib
                ),
            )
        } else {
            (
                "large-v3-turbo-q5_0".to_string(),
                memoria.ram_total_mib >= 12_000,
                format!(
                    "{} ({} MiB VRAM): ggml-large-v3-turbo-q5_0 (~574 MiB) cabe com folga na VRAM sem OOM, com maior acuracia em PT-BR que medium, e diarizacao leve em CPU via ONNX.",
                    gpu.nome, gpu.vram_total_mib
                ),
            )
        };

        return RecomendacaoPerfil {
            perfil: PerfilHardware::GpuCuda,
            backend_asr,
            modelo_whisper_sugerido: modelo_whisper,
            diarizacao_sugerida: "ONNX Runtime (pyannote-seg-3.0 + wespeaker, sem HF_TOKEN)"
                .to_string(),
            sintese_padrao: "Nivel 1: Extrativo Local (0 tokens, <150 MiB RAM)".to_string(),
            suporta_slm_local: suporta_slm,
            justificativa,
        };
    }

    if aceleradores.vulkan_disponivel && memoria.ram_total_mib >= 7_500 {
        return RecomendacaoPerfil {
            perfil: PerfilHardware::GpuVulkan,
            backend_asr: "whisper.cpp (Vulkan)".to_string(),
            modelo_whisper_sugerido: "large-v3-turbo-q5_0".to_string(),
            diarizacao_sugerida: "ONNX Runtime (pyannote-seg-3.0 + wespeaker, sem HF_TOKEN)"
                .to_string(),
            sintese_padrao: "Nivel 1: Extrativo Local (0 tokens, <150 MiB RAM)".to_string(),
            suporta_slm_local: memoria.ram_total_mib >= 12_000,
            justificativa: "Vulkan disponivel permite acelerar large-v3-turbo-q5_0 em GPU integrada/dedicada sem instalar CUDA.".to_string(),
        };
    }

    if memoria.ram_total_mib >= 7_500 && cpu.threads_logicos >= 6 && tem_avx2_ou_neon {
        return RecomendacaoPerfil {
            perfil: PerfilHardware::CpuEquilibrado,
            backend_asr: "whisper.cpp (CPU SIMD)".to_string(),
            modelo_whisper_sugerido: "large-v3-turbo-q5_0".to_string(),
            diarizacao_sugerida: "ONNX Runtime (pyannote-seg-3.0 + wespeaker, sem HF_TOKEN)"
                .to_string(),
            sintese_padrao: "Nivel 1: Extrativo Local (0 tokens, <150 MiB RAM)".to_string(),
            suporta_slm_local: memoria.ram_total_mib >= 12_000,
            justificativa: "CPU multi-thread com SIMD (AVX2/NEON) e >=8 GiB RAM garante boa precisao com large-v3-turbo-q5_0 100% em CPU.".to_string(),
        };
    }

    RecomendacaoPerfil {
        perfil: PerfilHardware::CpuLeve,
        backend_asr: "whisper.cpp (CPU enxuto)".to_string(),
        modelo_whisper_sugerido: "base-q5_1".to_string(),
        diarizacao_sugerida: "sherpa-onnx (CPU ONNX leve)".to_string(),
        sintese_padrao: "Nivel 1: Extrativo Local (0 tokens, <150 MiB RAM)".to_string(),
        suporta_slm_local: false,
        justificativa:
            "Hardware enxuto detectado: perfil otimizado para baixo consumo de RAM e resposta rapida."
                .to_string(),
    }
}

fn coletar_info_sistema() -> InfoSistema {
    InfoSistema {
        sistema_operacional: std::env::consts::OS.to_string(),
        nome_distro: System::name().unwrap_or_else(|| "Desconhecido".to_string()),
        versao_so: System::os_version().unwrap_or_else(|| "Desconhecida".to_string()),
        versao_kernel: System::kernel_version().unwrap_or_else(|| "Desconhecido".to_string()),
        arquitetura: std::env::consts::ARCH.to_string(),
    }
}

fn coletar_info_cpu(sys: &System) -> InfoCpu {
    let modelo = sys
        .cpus()
        .first()
        .map(|c| c.brand().trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "CPU Desconhecida".to_string());

    InfoCpu {
        modelo,
        nucleos_fisicos: sys.physical_core_count(),
        threads_logicos: sys.cpus().len(),
        instrucoes_simd: detectar_simd(),
    }
}

fn detectar_simd() -> Vec<String> {
    let mut flags = Vec::new();
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        if std::is_x86_feature_detected!("sse4.2") {
            flags.push("SSE4.2".to_string());
        }
        if std::is_x86_feature_detected!("avx") {
            flags.push("AVX".to_string());
        }
        if std::is_x86_feature_detected!("avx2") {
            flags.push("AVX2".to_string());
        }
        if std::is_x86_feature_detected!("fma") {
            flags.push("FMA".to_string());
        }
        if std::is_x86_feature_detected!("f16c") {
            flags.push("F16C".to_string());
        }
        if std::is_x86_feature_detected!("avx512f") {
            flags.push("AVX-512".to_string());
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            flags.push("NEON".to_string());
        }
    }
    flags
}

fn coletar_info_memoria(sys: &System) -> InfoMemoria {
    const MIB: u64 = 1024 * 1024;
    InfoMemoria {
        ram_total_mib: sys.total_memory() / MIB,
        ram_disponivel_mib: sys.available_memory() / MIB,
        swap_total_mib: sys.total_swap() / MIB,
    }
}

fn coletar_info_armazenamento(diretorio_alvo: &Path) -> InfoArmazenamento {
    let disks = Disks::new_with_refreshed_list();
    let caminho_existente = encontrar_ancestral_existente(diretorio_alvo);

    let espaco_livre_gib = caminho_existente.and_then(|alvo| {
        disks
            .iter()
            .filter(|d| alvo.starts_with(d.mount_point()))
            .max_by_key(|d| d.mount_point().as_os_str().len())
            .map(|d| d.available_space() as f64 / (1024.0 * 1024.0 * 1024.0))
    });

    InfoArmazenamento {
        diretorio_cache: diretorio_alvo.display().to_string(),
        espaco_livre_gib,
    }
}

fn encontrar_ancestral_existente(caminho: &Path) -> Option<&Path> {
    let mut atual = Some(caminho);
    while let Some(p) = atual {
        if p.exists() {
            return Some(p);
        }
        atual = p.parent();
    }
    None
}

fn coletar_info_aceleradores() -> InfoAceleradores {
    InfoAceleradores {
        gpu_nvidia: detectar_gpu_nvidia(),
        vulkan_disponivel: detectar_vulkan(),
    }
}

fn detectar_gpu_nvidia() -> Option<InfoGpuNvidia> {
    let saida = Command::new("nvidia-smi")
        .args([
            "--query-gpu=name,memory.total,driver_version",
            "--format=csv,noheader,nounits",
        ])
        .output()
        .ok()?;

    if !saida.status.success() {
        return None;
    }

    let texto = String::from_utf8_lossy(&saida.stdout);
    interpretar_saida_nvidia_smi(&texto)
}

/// Interpreta a primeira linha CSV de `nvidia-smi --query-gpu=name,memory.total,driver_version`.
pub fn interpretar_saida_nvidia_smi(texto: &str) -> Option<InfoGpuNvidia> {
    let linha = texto.lines().find(|l| !l.trim().is_empty())?;
    let partes: Vec<&str> = linha.split(',').map(str::trim).collect();
    if partes.len() < 3 {
        return None;
    }
    let vram_total_mib = partes[1].parse::<u64>().ok()?;
    Some(InfoGpuNvidia {
        nome: partes[0].to_string(),
        vram_total_mib,
        versao_driver: partes[2].to_string(),
    })
}

fn detectar_vulkan() -> bool {
    if comando_disponivel("vulkaninfo") {
        if let Ok(out) = Command::new("vulkaninfo").arg("--summary").output() {
            if out.status.success() {
                return true;
            }
        }
    }

    #[cfg(target_os = "linux")]
    {
        for lib in [
            "/usr/lib/x86_64-linux-gnu/libvulkan.so.1",
            "/usr/lib/aarch64-linux-gnu/libvulkan.so.1",
            "/usr/lib64/libvulkan.so.1",
            "/usr/lib/libvulkan.so.1",
        ] {
            if Path::new(lib).exists() {
                return true;
            }
        }
    }

    false
}

fn coletar_info_audio() -> InfoAudio {
    #[cfg(target_os = "windows")]
    {
        return InfoAudio {
            backend: BackendAudio::Wasapi,
            versao_servidor: Some("Windows WASAPI".to_string()),
            dispositivos_entrada: Vec::new(),
            dispositivos_saida: Vec::new(),
        };
    }

    #[cfg(not(target_os = "windows"))]
    {
        if let Ok(out) = Command::new("wpctl").arg("status").output() {
            if out.status.success() {
                let texto = String::from_utf8_lossy(&out.stdout);
                return interpretar_saida_wpctl_status(&texto);
            }
        }

        if let Ok(out) = Command::new("pactl").arg("info").output() {
            if out.status.success() {
                let texto = String::from_utf8_lossy(&out.stdout);
                let eh_pipewire = texto.to_ascii_lowercase().contains("pipewire");
                let versao = texto
                    .lines()
                    .find(|l| l.starts_with("Server Name:") || l.starts_with("Nome do servidor:"))
                    .map(|l| l.trim().to_string());
                return InfoAudio {
                    backend: if eh_pipewire {
                        BackendAudio::PipeWire
                    } else {
                        BackendAudio::PulseAudio
                    },
                    versao_servidor: versao,
                    dispositivos_entrada: Vec::new(),
                    dispositivos_saida: Vec::new(),
                };
            }
        }

        InfoAudio {
            backend: BackendAudio::Desconhecido,
            versao_servidor: None,
            dispositivos_entrada: Vec::new(),
            dispositivos_saida: Vec::new(),
        }
    }
}

/// Faz o parsing da saída de `wpctl status` extraindo versão do PipeWire, entradas e saídas.
pub fn interpretar_saida_wpctl_status(texto: &str) -> InfoAudio {
    let mut versao_servidor = None;
    let mut dispositivos_entrada = Vec::new();
    let mut dispositivos_saida = Vec::new();

    #[derive(Clone, Copy, PartialEq, Eq)]
    enum SecaoAudio {
        Nenhuma,
        Sinks,
        Sources,
        Filters,
    }

    let mut em_audio = false;
    let mut secao = SecaoAudio::Nenhuma;

    for linha in texto.lines() {
        let trim = linha.trim();

        if versao_servidor.is_none() && trim.starts_with("PipeWire") {
            let versao = trim
                .split('[')
                .nth(1)
                .and_then(|s| s.split(',').next())
                .map(|v| format!("PipeWire {}", v.trim()))
                .unwrap_or_else(|| "PipeWire".to_string());
            versao_servidor = Some(versao);
            continue;
        }

        if trim == "Audio" {
            em_audio = true;
            secao = SecaoAudio::Nenhuma;
            continue;
        }

        if em_audio && (trim == "Video" || trim == "Settings") {
            break;
        }

        if !em_audio {
            continue;
        }

        if trim.contains("Sinks:") {
            secao = SecaoAudio::Sinks;
            continue;
        }
        if trim.contains("Sources:") {
            secao = SecaoAudio::Sources;
            continue;
        }
        if trim.contains("Filters:") {
            secao = SecaoAudio::Filters;
            continue;
        }
        if trim.contains("Devices:") || trim.contains("Streams:") {
            secao = SecaoAudio::Nenhuma;
            continue;
        }

        match secao {
            SecaoAudio::Sinks => {
                if let Some(disp) = extrair_item_wpctl(linha, DirecaoAudio::Saida) {
                    dispositivos_saida.push(disp);
                }
            }
            SecaoAudio::Sources => {
                if let Some(disp) = extrair_item_wpctl(linha, DirecaoAudio::Entrada) {
                    dispositivos_entrada.push(disp);
                }
            }
            SecaoAudio::Filters => {
                if linha.contains("[Audio/Sink]") {
                    if let Some(disp) = extrair_item_wpctl(linha, DirecaoAudio::Saida) {
                        dispositivos_saida.push(disp);
                    }
                } else if linha.contains("[Audio/Source]") {
                    if let Some(disp) = extrair_item_wpctl(linha, DirecaoAudio::Entrada) {
                        dispositivos_entrada.push(disp);
                    }
                }
            }
            SecaoAudio::Nenhuma => {}
        }
    }

    InfoAudio {
        backend: BackendAudio::PipeWire,
        versao_servidor,
        dispositivos_entrada,
        dispositivos_saida,
    }
}

fn extrair_item_wpctl(linha: &str, direcao: DirecaoAudio) -> Option<DispositivoAudio> {
    let limpa =
        linha.trim_start_matches(|c: char| c.is_whitespace() || matches!(c, '│' | '├' | '└' | '─'));
    let (padrao, resto) = if let Some(sem_estrela) = limpa.strip_prefix('*') {
        (true, sem_estrela.trim_start())
    } else {
        (false, limpa)
    };

    let (id_str, nome_bruto) = resto.split_once('.')?;
    let id_limpo = id_str.trim();
    if id_limpo.is_empty() || !id_limpo.chars().all(|c| c.is_ascii_digit()) {
        return None;
    }

    let nome = nome_bruto
        .split('[')
        .next()
        .unwrap_or(nome_bruto)
        .trim()
        .to_string();

    if nome.is_empty() || nome.starts_with("dummy_") {
        return None;
    }

    Some(DispositivoAudio {
        id: id_limpo.to_string(),
        nome,
        direcao,
        padrao,
    })
}

fn coletar_info_ferramentas() -> InfoFerramentas {
    InfoFerramentas {
        pw_record: comando_disponivel("pw-record"),
        wpctl: comando_disponivel("wpctl"),
        ffmpeg: comando_disponivel("ffmpeg"),
        cmake: comando_disponivel("cmake"),
        clang: comando_disponivel("clang"),
    }
}

fn comando_disponivel(nome: &str) -> bool {
    let Some(paths) = std::env::var_os("PATH") else {
        return false;
    };
    std::env::split_paths(&paths).any(|dir| {
        let candidato = dir.join(nome);
        candidato.is_file()
    })
}

fn mib_para_gib(mib: u64) -> f64 {
    mib as f64 / 1024.0
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cpu_padrao(threads: usize, simd: &[&str]) -> InfoCpu {
        InfoCpu {
            modelo: "CPU Teste".to_string(),
            nucleos_fisicos: Some(threads / 2),
            threads_logicos: threads,
            instrucoes_simd: simd.iter().map(|s| (*s).to_string()).collect(),
        }
    }

    #[test]
    fn classifica_gpu_nvidia_4gib_como_cuda_com_modelo_q5() {
        let rec = classificar_perfil_hardware(
            &cpu_padrao(12, &["AVX2", "FMA"]),
            &InfoMemoria {
                ram_total_mib: 14_336,
                ram_disponivel_mib: 6_144,
                swap_total_mib: 4_096,
            },
            &InfoAceleradores {
                gpu_nvidia: Some(InfoGpuNvidia {
                    nome: "NVIDIA GeForce GTX 1650".to_string(),
                    vram_total_mib: 4_096,
                    versao_driver: "595.112.07".to_string(),
                }),
                vulkan_disponivel: true,
            },
        );

        assert_eq!(rec.perfil, PerfilHardware::GpuCuda);
        assert_eq!(rec.modelo_whisper_sugerido, "large-v3-turbo-q5_0");
        assert!(rec.suporta_slm_local);
    }

    #[test]
    fn classifica_notebook_sem_gpu_com_avx2_como_cpu_equilibrado() {
        let rec = classificar_perfil_hardware(
            &cpu_padrao(8, &["AVX2"]),
            &InfoMemoria {
                ram_total_mib: 8_192,
                ram_disponivel_mib: 4_096,
                swap_total_mib: 2_048,
            },
            &InfoAceleradores {
                gpu_nvidia: None,
                vulkan_disponivel: false,
            },
        );

        assert_eq!(rec.perfil, PerfilHardware::CpuEquilibrado);
        assert_eq!(rec.modelo_whisper_sugerido, "large-v3-turbo-q5_0");
        assert!(!rec.suporta_slm_local);
    }

    #[test]
    fn classifica_maquina_com_vulkan_integrado_como_gpu_vulkan() {
        let rec = classificar_perfil_hardware(
            &cpu_padrao(8, &["AVX2"]),
            &InfoMemoria {
                ram_total_mib: 16_384,
                ram_disponivel_mib: 9_000,
                swap_total_mib: 2_048,
            },
            &InfoAceleradores {
                gpu_nvidia: None,
                vulkan_disponivel: true,
            },
        );

        assert_eq!(rec.perfil, PerfilHardware::GpuVulkan);
        assert!(rec.suporta_slm_local);
    }

    #[test]
    fn classifica_maquina_modesta_como_cpu_leve() {
        let rec = classificar_perfil_hardware(
            &cpu_padrao(4, &["SSE4.2"]),
            &InfoMemoria {
                ram_total_mib: 4_096,
                ram_disponivel_mib: 2_200,
                swap_total_mib: 1_024,
            },
            &InfoAceleradores {
                gpu_nvidia: None,
                vulkan_disponivel: false,
            },
        );

        assert_eq!(rec.perfil, PerfilHardware::CpuLeve);
        assert_eq!(rec.modelo_whisper_sugerido, "base-q5_1");
        assert!(!rec.suporta_slm_local);
    }

    #[test]
    fn interpreta_saida_nvidia_smi_valida() {
        let gpu = interpretar_saida_nvidia_smi("NVIDIA GeForce GTX 1650, 4096, 595.112.07\n")
            .expect("deve parsear GPU");
        assert_eq!(gpu.nome, "NVIDIA GeForce GTX 1650");
        assert_eq!(gpu.vram_total_mib, 4096);
        assert_eq!(gpu.versao_driver, "595.112.07");
    }

    #[test]
    fn interpreta_saida_real_do_wpctl_status() {
        let amostra = r#"
PipeWire 'pipewire-0' [1.6.2, usuario@host, cookie:123]
Audio
 ├─ Devices:
 │      59. Áudio interno [alsa]
 ├─ Sinks:
 │      58. Áudio interno Estéreo analógico [vol: 0.31]
 │      88. JBL Tune 770NC [vol: 0.81]
 ├─ Sources:
 │     107. Áudio interno Estéreo analógico [vol: 0.36]
 ├─ Filters:
 │    - loopback-7172-11
 │      42. dummy_source [Audio/Source]
 │    - loopback-7172-19
 │  *   90. bluez_output.A8:E6 [Audio/Sink]
 │    - loopback-7172-20
 │  *   98. bluez_input.A8:E6 [Audio/Source]
Video
"#;

        let info = interpretar_saida_wpctl_status(amostra);
        assert_eq!(info.backend, BackendAudio::PipeWire);
        assert_eq!(info.versao_servidor.as_deref(), Some("PipeWire 1.6.2"));
        assert_eq!(info.dispositivos_saida.len(), 3);
        assert_eq!(info.dispositivos_entrada.len(), 2);
        assert!(info
            .dispositivos_entrada
            .iter()
            .any(|d| d.id == "98" && d.padrao));
        assert!(!info
            .dispositivos_entrada
            .iter()
            .any(|d| d.nome.contains("dummy_")));
    }

    #[test]
    fn marca_falha_quando_ram_e_disco_estao_criticos() {
        let rel = montar_relatorio(
            InfoSistema {
                sistema_operacional: "linux".to_string(),
                nome_distro: "Ubuntu".to_string(),
                versao_so: "26.04".to_string(),
                versao_kernel: "7.0".to_string(),
                arquitetura: "x86_64".to_string(),
            },
            cpu_padrao(2, &[]),
            InfoMemoria {
                ram_total_mib: 2_048,
                ram_disponivel_mib: 800,
                swap_total_mib: 0,
            },
            InfoArmazenamento {
                diretorio_cache: "/tmp/cache".to_string(),
                espaco_livre_gib: Some(0.8),
            },
            InfoAceleradores {
                gpu_nvidia: None,
                vulkan_disponivel: false,
            },
            InfoAudio {
                backend: BackendAudio::Desconhecido,
                versao_servidor: None,
                dispositivos_entrada: vec![],
                dispositivos_saida: vec![],
            },
            InfoFerramentas {
                pw_record: false,
                wpctl: false,
                ffmpeg: false,
                cmake: false,
                clang: false,
            },
        );

        assert!(!rel.pronto_para_configurar);
        assert_eq!(
            rel.verificacoes
                .iter()
                .filter(|v| v.status == StatusVerificacao::Falha)
                .count(),
            2
        );
    }
}
