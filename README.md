# Módulo 39 - XGBoost para Propensão de Compra

Projeto de classificação binária para prever propensão de compra de carros usando XGBoost.

## Dataset
- **Fonte**: `CARRO_CLIENTES.csv` (1000 amostras)
- **Features**: Gender, Age, AnnualSalary
- **Target**: Purchased (0/1)
- **Desbalanceamento**: ~60% não compra / 40% compra

## Pipeline
1. **EDA**: Correlação, missing values, encoding (LabelEncoder no Gender)
2. **Split**: 80/20 estratificado (`stratify=y`)
3. **Modelo**: XGBoost com hiperparâmetros otimizados
   - `scale_pos_weight=1.48` (correção desbalanceamento)
   - `max_depth=4`, `learning_rate=0.1`, `n_estimators=200`
   - `early_stopping_rounds=10`
4. **Validação**: StratifiedKFold (5 folds) + métricas de treino/teste
5. **Threshold otimizado**: Índice de Youden (ROC) + melhor F1 (Precision-Recall)
   - Threshold final: **0.4363**
6. **Avaliação**: Accuracy 92.5%, F1-score classe 1 = 0.91
7. **Feature Importance**: Age (0.59) > AnnualSalary (0.34) > Gender (0.07)
8. **Interpretabilidade**: SHAP values

## Resultados Principais

| Métrica | Valor |
|---------|-------|
| Accuracy | 92.5% |
| Precision (classe 1) | 0.90 |
| Recall (classe 1) | 0.93 |
| F1-score (classe 1) | 0.91 |
| AUC-ROC | 0.975 |

## Arquivos
- `MOD39_EXERCICIO1.ipynb` — Notebook principal (completo)
- `MOD39_EXERCICIO.ipynb` — Versão simplificada
- `CARRO_CLIENTES.csv` — Dataset

## Como rodar
```bash
pip install xgboost scikit-learn pandas matplotlib seaborn shap
jupyter notebook MOD39_EXERCICIO1.ipynb
```