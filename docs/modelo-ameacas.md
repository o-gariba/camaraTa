# Modelo de Ameaças e Segurança — `camaraTa`

## Escopo e Ativos Protegidos

O `camaraTa` lida com ativos de alta sensibilidade pessoal e organizacional:
1. **Áudios brutos de reuniões (`.wav`)** contendo vozes e discussões privadas.
2. **Transcrições e atas (`.md`, `.json`)** contendo nomes, decisões e eventuais dados pessoais (PII).
3. **Assinaturas de voz locais** (vetores matemáticos de embeddings, quando habilitados).
4. **Chaves de API opcionais** (DeepSeek, Gemini ou servidor remoto), apenas quando o usuário ativar o Nível 3.
5. **Integridade dos binários e modelos ML** baixados no comando `configurar`.

## Ameaças Mapeadas e Controles

| Ameaça | Impacto | Controle Arquitetural |
|---|---|---|
| Vazamento de gravações/transcrições para a nuvem | Crítico | Modo **offline-first** estrito: nenhuma conexão de rede nos comandos `gravar`, `processar`, `participantes` ou `sintetizar` (N1/N2). |
| Envio acidental de dados pessoais em adapter N3 | Alto | Adapters externos exigem opt-in explícito e passam por `FiltroPii` configurável (CPF, e-mail, telefone, anonimização de nomes). |
| Leitura local por outros usuários do sistema | Alto | Diretórios de configuração/dados XDG com permissão `0700` e arquivos `0600`; opção `--audio-efemero` para remover/sobrescrever WAVs após validação; criptografia em repouso na V4. |
| Exposição de credenciais em disco ou `ps aux` | Alto | Segredos nunca aceitos por flag CLI nem gravados em `config.toml`; uso do cofre do SO (`libsecret`/Credential Manager) ou variáveis de ambiente com redação automática nos logs. |
| Adulteração de modelos ML no download (MITM/comprometimento) | Crítico | Manifesto versionado com verificação obrigatória de **SHA-256** antes de instalar o modelo; remoção automática de arquivos corrompidos. |
| Injeção de comandos / Path Traversal | Alto | Proibição de `shell=True`/invocação via shell; validação canônica de caminhos de sessão e argumentos tipados. |
| Vazamento acidental no repositório Git | Crítico | `.gitignore` rigoroso + hook `.githooks/pre-commit` + portão automático no GitHub Actions bloqueando `.wav`, modelos e `.env`. |
| Supply chain de dependências e releases | Alto | Lockfile `Cargo.lock` versionado, auditoria (`cargo-audit`), releases reproduzíveis com checksums e SBOM a partir da V4/V5. |
