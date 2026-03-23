# ENHANCED-IMPUTATION-PREDICTION

## 📋 Visão Geral

Este projeto implementa um sistema de imputação e predição de dados de séries temporais com comparação entre métodos de stacking e modelos baseline.

## 🚀 Como Começar

Este projeto segue um fluxo de execução em **duas etapas principais**:

### **Etapa 1: Imputation (Imputação de Dados)**

O primeiro passo é executar o notebook de imputação:

```
code/imputation/imputation.ipynb
```

Este notebook realiza:
- Carregamento e preparação dos dados originais
- Aplicação de diferentes métodos de imputação (KNNImputer, BackwardFill, ForwardFill, Mean, Median)
- Geração dos arquivos imputados na pasta `datasets/imputed-series/`

**Como executar:**
1. Abra o notebook `code/imputation/imputation.ipynb`
2. Execute todas as células do notebook
3. Aguarde a conclusão da imputação dos dados

### **Etapa 2: Prediction Model Training (Treinamento de Modelos)**

Após a conclusão da imputação, siga as instruções detalhadas em:

```
prediction_stacking_vs_baseline/Prediction_Model_Trainer.md
```

Este documento contém:
- Instruções para treinamento dos modelos de predição
- Comparação entre método de stacking e modelos baseline
- Exemplos de como executar os scripts de treinamento
- Interpretação dos resultados

## 📁 Estrutura do Projeto

```
├── code/
│   ├── analysis/              # Scripts de análise
│   ├── imputation/            # Notebook de imputação ⭐ (Executar primeiro!)
│   └── pre-process-series/    # Pré-processamento
├── datasets/
│   ├── originals/             # Dados originais
│   └── imputed-series/        # Dados após imputação (gerado na Etapa 1)
├── prediction_stacking_vs_baseline/
│   ├── Prediction_Model_Trainer.md  # ⭐ Instruções de execução (Etapa 2)
│   ├── trainer_model/               # Scripts de treinamento
│   └── graphics_comparison/         # Visualizações
└── results/                   # Resultados finais
```

## ✅ Checklist de Execução

- [ ] 1. Rodar o notebook: `code/imputation/imputation.ipynb`
- [ ] 2. Verificar se os dados foram gerados em `datasets/imputed-series/`
- [ ] 3. Ler e seguir as instruções em `prediction_stacking_vs_baseline/Prediction_Model_Trainer.md`
- [ ] 4. Executar os scripts de treinamento conforme as instruções
- [ ] 5. Analisar os resultados em `results/`

## 📖 Mais Informações

Para detalhes técnicos sobre o treinamento dos modelos e comparação de resultados, consulte:
- [Prediction Model Trainer Documentation](prediction_stacking_vs_baseline/Prediction_Model_Trainer.md)

## 📝 Requisitos

Verifique o arquivo `requirements.txt` para todas as dependências necessárias.