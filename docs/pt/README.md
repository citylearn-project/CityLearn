# Documentação em português

Guias de utilização, configuração e desenvolvimento. A versão inglesa encontra-se
em `docs/*.md`; os identificadores de campos, classes e KPIs mantêm o nome da API.

A versão inglesa é a referência. Cada guia inglês tem uma tradução aqui, com as
mesmas secções, factos e exemplos de código. As notas de versão são atualizadas
com cada alteração e podem agrupar as entradas de outra forma. Em caso de
diferença, prevalece a versão inglesa.

| Guia | Conteúdo |
|---|---|
| [Executar simulações](running_simulations.md) | Instalação, exemplos, parâmetros, CLI e exportação. |
| [Funcionalidades](features.md) | Equipamentos e serviços disponíveis. |
| [Schema](schema_reference.md) | Todas as chaves do schema: edifícios, equipamentos, VE, topologia, mercado e serviços. |
| [Schema de referência completo](schema_full_reference.md) | Um schema com todas as opções, explicado chave a chave. |
| [Datasets](dataset_reference.md) | Ficheiros, CSV/Parquet e conversão de unidades. |
| [Modos de mercado comunitário e liquidação](community_market_modes.md) | Operação só com a rede, liquidação ex-post, leilão duplo P2P e mecanismos personalizados. |
| [Modos de mobilidade dos VE](mobility_modes.md) | Horários de carregamento e integração com o SUMO. |
| [Fornecedores de mobilidade](mobility_provider.md) | Ligações dos VE escritas durante o episódio por um simulador de tráfego. |
| [REC de Portugal](portugal_rec_datasets.md) | Quatro comunidades portuguesas e cenários de avaliação. |
| [Unidades](data_unit_contract.md) | Contrato de energia, potência, preços e duração dos passos. |
| [Observações](observations_reference.md) | Campos, unidades, tabelas de entidades e relações. |
| [Ações](actions_reference.md) | Intervalos e significado físico das ações. |
| [Interfaces](interfaces_flat_entity.md) | Vetores e tabelas de entidades. |
| [Scorecard](scorecard.md) | Como ler um conjunto compacto de KPIs. |
| [Referências (baselines)](baselines.md) | O controlador BAU e as referências por detrás dos KPIs. |
| [KPIs](kpis_reference.md) | Definições, unidades e famílias de indicadores. |
| [Catálogo de KPIs](KPI_V2_TREE.md) | Todos os nomes de KPI emitidos por `evaluate_v2()`. |
| [Várias comunidades](multi_community_reference.md) | Sincronização e indicadores agregados. |
| [Robustez](robustness_reference.md) | Eventos nos dados, ações e disponibilidade dos equipamentos. |
| [Validação e desempenho](validation.md) | Escolher auditorias e consultar resultados medidos. |
| [Migração](migration.md) | Atualizar um projeto existente para o CityLearn v3. |
| [Desenvolvimento](developer_guide.md) | Ambiente local, testes e arquitetura. |
| [Publicação](publishing.md) | CI, tags, pacote e verificações. |
| [Versões atuais](releases.md) | Alterações, compatibilidade e validação. |
| [Versões anteriores](releases_archive.md) | Histórico e evidência preservada. |
| [Datasets retirados](retired_datasets.md) | Formatos de datasets que deixaram de ser distribuídos. |
