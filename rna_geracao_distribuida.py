# -*- coding: utf-8 -*-
"""Previsão da evolução da geração distribuída no Brasil com uma rede neural MLP."""

# ============================================================
# ELE0604 — REDES NEURAIS ARTIFICIAIS — UFRN
# RNA CAPAZ DE PREVER A EVOLUÇÃO DA GERAÇÃO DISTRIBUÍDA NO BRASIL
# ============================================================
# Grupo:
#   Pedro Lucas dos Santos Campos
#   Raíssa Priscila Crispim da Silva
#   Robert Marques Gonçalves
#   Samuel Lucas de Souza
#   Carlos Eduardo Oliveira Dutra
#   Levi da Silva Lopes
#
# Docente: Allan de Medeiros Martins
# ============================================================


# ============================================================
# CÉLULA 1 — IMPORTAÇÃO DE BIBLIOTECAS
# ============================================================
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import KFold, train_test_split
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from statsmodels.graphics.tsaplots import plot_acf
from scipy.stats import gaussian_kde
import warnings
warnings.filterwarnings('ignore')

# Paleta de cores
BLUE   = '#2563EB'; ORANGE = '#F59E0B'; GREEN  = '#10B981'
RED    = '#EF4444'; PURPLE = '#8B5CF6'; GRAY   = '#6B7280'
TEAL   = '#0891B2'; PINK   = '#EC4899'

plt.rcParams.update({
    'font.family': 'DejaVu Sans',
    'axes.spines.top': False, 'axes.spines.right': False,
    'axes.grid': True, 'grid.alpha': 0.3,
    'figure.facecolor': 'white', 'axes.facecolor': '#FAFAFA',
})

print("✅ Bibliotecas importadas com sucesso.")


# ============================================================
# CÉLULA 2 — CARREGAMENTO E PREPARAÇÃO DOS DADOS
# ============================================================
# O arquivo de dados deve estar em dados/Rascunho.xlsx

df = pd.read_excel('dados/Rascunho.xlsx')
df_clean = df.dropna().copy()

print(f"Dataset completo: {df.shape}")
print(f"Dataset sem NaN:  {df_clean.shape}")
print(f"Período: {int(df_clean['Ano'].min())} – {int(df_clean['Ano'].max())}")
print("\nColunas disponíveis:")
for c in df.columns: print(f"  • {c}")

# Variáveis de entrada e saída
features = [
    'Ano',
    'Potencia_Nova_Kw',
    'Novos_Empreendimentos',
    'Potencia_Acumulada_Kw',
    'Empreendimentos_Acumulados',
    'Potencia_Media_por_Empreendimento_Kw',
    'Crescimento_Potencia_%',
    'Crescimento_Empreendimentos_%'
]
target = 'Saida_Potencia_Acumulada_Ano_Seguinte_Kw'

X = df_clean[features].values
y = df_clean[target].values

print(f"\nEntradas (n={X.shape[1]}): {features}")
print(f"Saída:  {target}")


# ============================================================
# CÉLULA 3 — ESTATÍSTICAS DESCRITIVAS
# ============================================================
print("=" * 65)
print("ESTATÍSTICAS DESCRITIVAS")
print("=" * 65)
stats = df_clean[features + [target]].describe().round(2)
print(stats.to_string())


# ============================================================
# CÉLULA 4 — ANÁLISE EXPLORATÓRIA: VARIÁVEL DE SAÍDA
# ============================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
fig.suptitle('Distribuição da Variável de Saída — Potência Acumulada (Ano Seguinte)',
             fontsize=13, fontweight='bold')

y_gw = df_clean[target] / 1e6

ax1.hist(y_gw, bins=25, color=BLUE, alpha=0.75, edgecolor='white')
ax1.axvline(y_gw.mean(),   color=RED,    lw=2, ls='--', label=f'Média: {y_gw.mean():.1f} GW')
ax1.axvline(y_gw.median(), color=ORANGE, lw=2, ls=':',  label=f'Mediana: {y_gw.median():.1f} GW')
ax1.set_xlabel('Potência Acumulada Ano Seguinte (GW)')
ax1.set_ylabel('Frequência')
ax1.set_title('Histograma de Frequência')
ax1.legend()

ax2.boxplot(y_gw, patch_artist=True,
            boxprops=dict(facecolor=BLUE, alpha=0.6),
            medianprops=dict(color=RED, lw=2),
            whiskerprops=dict(color=GRAY),
            flierprops=dict(marker='o', color=ORANGE, ms=5))
ax2.set_ylabel('Potência Acumulada (GW)')
ax2.set_title('Boxplot: Variável de Saída')
ax2.set_xticks([1]); ax2.set_xticklabels(['Saída'])

plt.tight_layout()
plt.savefig('figuras/fig1_variavel_alvo.png', dpi=150, bbox_inches='tight')
plt.show()


# ============================================================
# CÉLULA 5 — ANÁLISE EXPLORATÓRIA: VARIÁVEIS DE ENTRADA
# ============================================================
vars4 = [
    ('Potencia_Acumulada_Kw',   'Potência Acumulada (kW)', BLUE),
    ('Potencia_Nova_Kw',        'Potência Nova (kW)',      GREEN),
    ('Novos_Empreendimentos',   'Novos Empreendimentos',   ORANGE),
    ('Crescimento_Potencia_%',  'Crescimento Pot. (%)',    PURPLE),
]

fig, axes = plt.subplots(4, 2, figsize=(12, 18))
fig.suptitle('Distribuição das Variáveis de Entrada', fontsize=13, fontweight='bold')

for i, (col, label, color) in enumerate(vars4):
    data = df_clean[col]
    ax1, ax2 = axes[i, 0], axes[i, 1]

    ax1.hist(data, bins=20, color=color, alpha=0.7, edgecolor='white')
    ax1.axvline(data.mean(),   color=RED,   lw=1.8, ls='--', label='Média')
    ax1.axvline(data.median(), color='black', lw=1.8, ls=':', label='Mediana')
    ax1.set_title(f'Distribuição: {label}', fontweight='bold', fontsize=9)
    ax1.set_ylabel('Frequência'); ax1.legend(fontsize=7)

    ax2.boxplot(data, patch_artist=True,
                boxprops=dict(facecolor=color, alpha=0.6),
                medianprops=dict(color=RED, lw=2))
    ax2.set_title(f'Boxplot: {label}', fontweight='bold', fontsize=9)
    ax2.set_xticks([1]); ax2.set_xticklabels([label], fontsize=7)

plt.tight_layout()
plt.savefig('figuras/fig2_distribuicao_entradas.png', dpi=150, bbox_inches='tight')
plt.show()


# ============================================================
# CÉLULA 6 — EVOLUÇÃO TEMPORAL DAS VARIÁVEIS
# ============================================================
fig, axes = plt.subplots(3, 1, figsize=(12, 13))
fig.suptitle('Evolução Temporal das Variáveis Principais', fontsize=13, fontweight='bold')

# Potência Acumulada
ax = axes[0]
ax.plot(df['Ano'], df['Potencia_Acumulada_Kw']/1e6, color=BLUE, lw=2)
ax.fill_between(df['Ano'], df['Potencia_Acumulada_Kw']/1e6, alpha=0.15, color=BLUE)
ax.set_title('Ano × Potência Acumulada (GW)', fontweight='bold')
ax.set_ylabel('GW')

# Empreendimentos Acumulados
ax = axes[1]
ax.bar(df['Ano'], df['Empreendimentos_Acumulados'], color=GREEN, alpha=0.7, width=0.8)
ax.set_title('Ano × Empreendimentos Acumulados', fontweight='bold')
ax.set_ylabel('Quantidade')

# Crescimento Percentual
dc = df.dropna(subset=['Crescimento_Potencia_%'])
ax = axes[2]
ax.bar(dc['Ano'], dc['Crescimento_Potencia_%'], color=ORANGE, alpha=0.8, width=0.8)
ax.axhline(dc['Crescimento_Potencia_%'].mean(), color=RED, lw=2, ls='--',
           label=f"Média: {dc['Crescimento_Potencia_%'].mean():.2f}%")
ax.set_title('Ano × Crescimento Percentual da Potência (%)', fontweight='bold')
ax.set_xlabel('Ano'); ax.set_ylabel('%')
ax.legend()

plt.tight_layout()
plt.savefig('figuras/fig3_evolucao_temporal.png', dpi=150, bbox_inches='tight')
plt.show()


# ============================================================
# CÉLULA 7 — GRÁFICOS DE DISPERSÃO (CORRELAÇÃO)
# ============================================================
x_vars = [
    ('Potencia_Acumulada_Kw',        'Potência Acumulada (kW)', BLUE),
    ('Potencia_Nova_Kw',             'Potência Nova (kW)',      GREEN),
    ('Novos_Empreendimentos',        'Novos Empreendimentos',   ORANGE),
    ('Empreendimentos_Acumulados',   'Empreend. Acumulados',    TEAL),
    ('Crescimento_Potencia_%',       'Crescimento Pot. (%)',    PURPLE),
    ('Crescimento_Empreendimentos_%','Crescimento Empreend.(%)',PINK),
]
saida = 'Saida_Potencia_Acumulada_Ano_Seguinte_Kw'

fig, axes = plt.subplots(3, 2, figsize=(13, 14))
fig.suptitle('Relações Entre Variáveis de Entrada e Saída', fontsize=13, fontweight='bold')

for ax, (col, label, color) in zip(axes.flat, x_vars):
    sub = df_clean[[col, saida]].dropna()
    ax.scatter(sub[col], sub[saida], alpha=0.5, color=color, s=25, edgecolors='none')
    z = np.polyfit(sub[col], sub[saida], 1)
    xr = np.linspace(sub[col].min(), sub[col].max(), 100)
    ax.plot(xr, np.poly1d(z)(xr), 'k--', lw=1.5, alpha=0.7)
    r = sub[col].corr(sub[saida])
    ax.set_title(f'{label}  (r = {r:.3f})', fontweight='bold', fontsize=9)
    ax.set_xlabel(label, fontsize=8)
    ax.set_ylabel('Saída: Pot. Acum. Ano+1', fontsize=8)

plt.tight_layout()
plt.savefig('figuras/fig4_dispersao.png', dpi=150, bbox_inches='tight')
plt.show()


# ============================================================
# CÉLULA 8 — MATRIZ DE CORRELAÇÃO
# ============================================================
cols_corr = features + [target]
labels_corr = ['Ano','Pot.\nNova','Novos\nEmpr.','Pot.\nAcum.','Empr.\nAcum.',
                'Pot.\nMéd/E','Cresc.\nPot%','Cresc.\nEmpr%','Saída\n(Y)']
corr = df_clean[cols_corr].corr()

fig, ax = plt.subplots(figsize=(10, 8))
mask = np.triu(np.ones_like(corr, dtype=bool))
sns.heatmap(corr, mask=mask, annot=True, fmt='.2f', cmap='RdYlGn', center=0,
            ax=ax, xticklabels=labels_corr, yticklabels=labels_corr,
            annot_kws={'size': 8}, linewidths=0.5)
ax.set_title('Matriz de Correlação de Pearson', fontweight='bold', fontsize=13)
plt.tight_layout()
plt.savefig('figuras/fig5_matriz_corr.png', dpi=150, bbox_inches='tight')
plt.show()


# ============================================================
# CÉLULA 9 — PRÉ-PROCESSAMENTO: NORMALIZAÇÃO MIN-MAX
# ============================================================
scaler_X = MinMaxScaler()
scaler_y = MinMaxScaler()

X_norm = scaler_X.fit_transform(X)
y_norm = scaler_y.fit_transform(y.reshape(-1, 1)).ravel()

print("✅ Normalização Min-Max aplicada.")
print(f"   X_norm — min: {X_norm.min():.4f}  max: {X_norm.max():.4f}")
print(f"   y_norm — min: {y_norm.min():.4f}  max: {y_norm.max():.4f}")
print(f"\nFórmula: x_norm = (x − x_min) / (x_max − x_min)")


# ============================================================
# CÉLULA 10 — CROSS VALIDATION K-FOLD (K=5)
# ============================================================
# Arquitetura: A = [8  16  12  8  1]
# Batch size  = 8 amostras por atualização de pesos
# Épocas      = 300 por fold
# Otimizador  = Adam (método do gradiente adaptativo)
# Função custo= MSE (Erro Quadrático Médio)

kf = KFold(n_splits=5, shuffle=True, random_state=42)
cv_mse_train, cv_mse_val, cv_r2_val = [], [], []
fold_results = []
colors_fold = [BLUE, GREEN, ORANGE, PURPLE, TEAL]
EPOCHS = 300

print("=" * 60)
print("CROSS VALIDATION — K-FOLD (K=5)")
print("=" * 60)

for fold, (tr_idx, val_idx) in enumerate(kf.split(X_norm)):
    X_tr, X_val = X_norm[tr_idx], X_norm[val_idx]
    y_tr, y_val = y_norm[tr_idx], y_norm[val_idx]

    mlp = MLPRegressor(
        hidden_layer_sizes=(16, 12, 8),  # L1=16, L2=12, L3=8
        activation='relu',               # ReLU nas camadas ocultas
        solver='adam',                   # Gradiente descendente adaptativo
        learning_rate_init=0.001,
        max_iter=1,                      # Controle manual por época
        warm_start=True,                 # Continua do estado anterior
        random_state=42,
        batch_size=8                     # Lote de 8 amostras
    )

    tr_losses, val_losses = [], []
    for epoch in range(EPOCHS):
        mlp.fit(X_tr, y_tr)
        mse_tr  = mean_squared_error(y_tr,  mlp.predict(X_tr))
        mse_val = mean_squared_error(y_val, mlp.predict(X_val))
        tr_losses.append(mse_tr)
        val_losses.append(mse_val)

    r2_fold = r2_score(y_val, mlp.predict(X_val))
    cv_mse_train.append(tr_losses[-1])
    cv_mse_val.append(val_losses[-1])
    cv_r2_val.append(r2_fold)
    fold_results.append({'fold': fold+1, 'tr': tr_losses, 'val': val_losses})

    print(f"Fold {fold+1}: MSE_treino={tr_losses[-1]:.6f} | "
          f"MSE_val={val_losses[-1]:.6f} | R²={r2_fold:.4f}")

print("\n--- Resumo ---")
print(f"MSE Treino:    {np.mean(cv_mse_train):.6f} ± {np.std(cv_mse_train):.6f}")
print(f"MSE Validação: {np.mean(cv_mse_val):.6f}  ± {np.std(cv_mse_val):.6f}")
print(f"R²  Validação: {np.mean(cv_r2_val):.4f}   ± {np.std(cv_r2_val):.4f}")


# ============================================================
# CÉLULA 11 — CURVAS DE APRENDIZADO (CROSS VALIDATION)
# ============================================================
from matplotlib.lines import Line2D

fig, ax = plt.subplots(figsize=(11, 5))

for fr in fold_results:
    c = colors_fold[fr['fold']-1]
    ax.plot(fr['tr'],  color=c, lw=1.2, alpha=0.55, ls='-')
    ax.plot(fr['val'], color=c, lw=1.2, alpha=0.55, ls='--')

legend_lines = [
    Line2D([0],[0], color='gray', lw=2, ls='-',  label='Treino (folds)'),
    Line2D([0],[0], color='gray', lw=2, ls='--', label='Validação (folds)'),
]
for i, c in enumerate(colors_fold):
    legend_lines.append(Line2D([0],[0], color=c, lw=2, label=f'Fold {i+1}'))

ax.legend(handles=legend_lines, fontsize=7, ncol=2)
ax.set_yscale('log')
ax.set_title('Dinâmica de Convergência — Cross Validation (5 Folds)', fontweight='bold')
ax.set_xlabel('Épocas'); ax.set_ylabel('MSE (escala log)')

plt.tight_layout()
plt.savefig('figuras/fig6_curvas_cv.png', dpi=150, bbox_inches='tight')
plt.show()


# ============================================================
# CÉLULA 12 — MODELO FINAL (80/20) + CURVAS DE APRENDIZADO
# ============================================================
X_tr_f, X_te_f, y_tr_f, y_te_f = train_test_split(
    X_norm, y_norm, test_size=0.2, random_state=42)

mlp_final = MLPRegressor(
    hidden_layer_sizes=(16, 12, 8),
    activation='relu',
    solver='adam',
    learning_rate_init=0.001,
    max_iter=1,
    warm_start=True,
    random_state=42,
    batch_size=8
)

tr_loss_f, te_loss_f = [], []
for epoch in range(EPOCHS):
    mlp_final.fit(X_tr_f, y_tr_f)
    tr_loss_f.append(mean_squared_error(y_tr_f, mlp_final.predict(X_tr_f)))
    te_loss_f.append(mean_squared_error(y_te_f, mlp_final.predict(X_te_f)))

    if epoch % 50 == 0:
        print(f"Época {epoch:3d} | MSE Treino={tr_loss_f[-1]:.5f} | MSE Teste={te_loss_f[-1]:.5f}")

# Curvas de aprendizado (modelo final)
fig, ax = plt.subplots(figsize=(11, 5))
ax.plot(tr_loss_f, color=BLUE, lw=2, label='Erro de Treino')
ax.plot(te_loss_f, color=RED,  lw=2, ls='--', label='Erro de Teste')
ax.set_yscale('log')
ax.set_title('Dinâmica de Convergência — Modelo Final (80/20)', fontweight='bold')
ax.set_xlabel('Épocas'); ax.set_ylabel('MSE (escala log)')
ax.legend(); plt.tight_layout()
plt.savefig('figuras/fig7_curvas_final.png', dpi=150, bbox_inches='tight')
plt.show()


# ============================================================
# CÉLULA 13 — AVALIAÇÃO FINAL (ESCALA ORIGINAL)
# ============================================================
# Inverter normalização para escala original (kW)
y_pred_norm = mlp_final.predict(X_te_f)
y_pred_orig = scaler_y.inverse_transform(y_pred_norm.reshape(-1,1)).ravel()
y_real_orig = scaler_y.inverse_transform(y_te_f.reshape(-1,1)).ravel()

r2   = r2_score(y_real_orig, y_pred_orig)
rmse = np.sqrt(mean_squared_error(y_real_orig, y_pred_orig))
mae  = mean_absolute_error(y_real_orig, y_pred_orig)

print("=" * 50)
print("AVALIAÇÃO FINAL — ESCALA ORIGINAL")
print("=" * 50)
print(f"R²   = {r2:.4f}  ({r2*100:.2f}% variância explicada)")
print(f"RMSE = {rmse/1e6:.4f} GW")
print(f"MAE  = {mae/1e6:.4f} GW")
print(f"\nCross Validation — R² médio: {np.mean(cv_r2_val):.4f} ± {np.std(cv_r2_val):.4f}")


# ============================================================
# CÉLULA 14 — ADERÊNCIA DO MODELO (SCATTER REAL vs PREVISTO)
# ============================================================
fig, ax = plt.subplots(figsize=(8, 7))
ax.scatter(y_real_orig/1e6, y_pred_orig/1e6,
           color=BLUE, alpha=0.7, s=40, edgecolors='none', label='Dados de Teste')
mn = min(y_real_orig.min(), y_pred_orig.min()) / 1e6
mx = max(y_real_orig.max(), y_pred_orig.max()) / 1e6
ax.plot([mn, mx], [mn, mx], 'r--', lw=2, label='Predição Perfeita')
ax.set_title(f'Aderência do Modelo  (R² = {r2:.4f})', fontweight='bold')
ax.set_xlabel('Potência Real (GW)')
ax.set_ylabel('Potência Prevista (GW)')
ax.legend(); plt.tight_layout()
plt.savefig('figuras/fig8_aderencia.png', dpi=150, bbox_inches='tight')
plt.show()


# ============================================================
# CÉLULA 15 — DISTRIBUIÇÃO DOS ERROS
# ============================================================
erros = (y_real_orig - y_pred_orig) / 1e6

fig, ax = plt.subplots(figsize=(9, 5))
ax.hist(erros, bins=15, color=BLUE, alpha=0.65, edgecolor='white',
        density=True, label='Erros')
kde = gaussian_kde(erros)
xx = np.linspace(erros.min(), erros.max(), 200)
ax.plot(xx, kde(xx), color=RED, lw=2.5, label='Densidade KDE')
ax.axvline(0, color='black', lw=1.5, ls='--', label='Erro Zero')
ax.set_title('Distribuição dos Erros de Predição', fontweight='bold')
ax.set_xlabel('Erro (Real − Previsto) [GW]'); ax.set_ylabel('Densidade')
ax.legend(); plt.tight_layout()
plt.savefig('figuras/fig9_distrib_erros.png', dpi=150, bbox_inches='tight')
plt.show()


# ============================================================
# CÉLULA 16 — AUTOCORRELAÇÃO DOS RESÍDUOS
# ============================================================
fig, ax = plt.subplots(figsize=(10, 5))
plot_acf(erros, ax=ax, lags=min(18, len(erros)-2), color=BLUE, alpha=0.05)
ax.set_title('Autocorrelação dos Resíduos (Verificação de Ruído Branco)', fontweight='bold')
ax.set_xlabel('Lag (Atraso)'); ax.set_ylabel('Autocorrelação')
plt.tight_layout()
plt.savefig('figuras/fig10_autocorr.png', dpi=150, bbox_inches='tight')
plt.show()


# ============================================================
# CÉLULA 17 — IMPORTÂNCIA DAS VARIÁVEIS (PESOS 1ª CAMADA)
# ============================================================
feat_labels = ['Ano', 'Pot.Nova', 'Novos\nEmpr.', 'Pot.\nAcum.',
               'Empr.\nAcum.', 'Pot.Méd/\nEmpr.', 'Cresc.\nPot%', 'Cresc.\nEmpr%']
importances = np.abs(mlp_final.coefs_[0]).mean(axis=1)

fig, ax = plt.subplots(figsize=(10, 5))
colors_imp = [RED if i == np.argmax(importances) else BLUE for i in range(len(importances))]
bars = ax.bar(feat_labels, importances, color=colors_imp, alpha=0.8, edgecolor='white')
for bar, val in zip(bars, importances):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.001,
            f'{val:.3f}', ha='center', va='bottom', fontsize=8, fontweight='bold')
ax.set_title('Importância Atribuída pela Rede (Pesos da 1ª Camada)', fontweight='bold')
ax.set_ylabel('Magnitude Média dos Pesos')
ax.set_xlabel('Variável de Entrada')
plt.tight_layout()
plt.savefig('figuras/fig11_importancia.png', dpi=150, bbox_inches='tight')
plt.show()

print("\nImportância por variável:")
for name, imp in sorted(zip(feat_labels, importances), key=lambda x: -x[1]):
    print(f"  {name.replace(chr(10),' '):20s}: {imp:.4f}")


# ============================================================
# CÉLULA 18 — TESTE DE ADERÊNCIA: REAL vs PREVISTO (SÉRIE)
# ============================================================
n_te = len(y_real_orig)
idx_plot = np.arange(n_te)
marg = np.abs(y_real_orig - y_pred_orig) / 1e6

fig, ax = plt.subplots(figsize=(12, 5))
ax.plot(idx_plot, y_real_orig/1e6, color=BLUE, lw=2, label='Valores Reais')
ax.plot(idx_plot, y_pred_orig/1e6, color=RED, lw=2, ls='--', label='Previsão da Rede')
ax.fill_between(idx_plot, y_real_orig/1e6 - marg, y_real_orig/1e6 + marg,
                alpha=0.15, color=ORANGE, label='Margem de Erro')
ax.set_title('Teste de Aderência: Real vs. Previsto (Amostra de Teste)', fontweight='bold')
ax.set_xlabel('Casos de Teste (Índice)')
ax.set_ylabel('Potência Acumulada (GW)')
ax.legend(); plt.tight_layout()
plt.savefig('figuras/fig12_real_previsto.png', dpi=150, bbox_inches='tight')
plt.show()


# ============================================================
# CÉLULA 19 — TABELA DE AMOSTRAS DO CONJUNTO DE TESTE
# ============================================================
print("=" * 65)
print("AMOSTRA DE 10 CASOS DO CONJUNTO DE TESTE")
print("=" * 65)
print(f"{'#':>3} {'Real (GW)':>12} {'Previsto (GW)':>14} {'Erro Abs.(GW)':>14} {'Erro (%)':>10}")
print("-" * 65)
for i in range(min(10, n_te)):
    r  = y_real_orig[i] / 1e6
    p  = y_pred_orig[i] / 1e6
    ea = abs(r - p)
    ep = abs(r - p) / r * 100 if r != 0 else 0
    print(f"{i+1:>3} {r:>12.3f} {p:>14.3f} {ea:>14.3f} {ep:>10.2f}")


# ============================================================
# CÉLULA 20 — VALIDAÇÃO COM NOVOS DADOS
# ============================================================
# Cenários hipotéticos (valores em kW)
novos_cenarios = pd.DataFrame({
    'Ano':                                    [2026,   2027,   2028],
    'Potencia_Nova_Kw':                       [15e6,   25e6,   40e6],
    'Novos_Empreendimentos':                  [800000, 1200000,1800000],
    'Potencia_Acumulada_Kw':                  [220e6,  250e6,  300e6],
    'Empreendimentos_Acumulados':             [5000000,6500000,8000000],
    'Potencia_Media_por_Empreendimento_Kw':   [44,     38,     37],
    'Crescimento_Potencia_%':                 [7.0,    13.6,   20.0],
    'Crescimento_Empreendimentos_%':          [19.0,   30.0,   23.0],
})

X_novos = scaler_X.transform(novos_cenarios[features].values)
y_pred_novos_norm = mlp_final.predict(X_novos)
y_pred_novos = scaler_y.inverse_transform(y_pred_novos_norm.reshape(-1,1)).ravel()

print("=" * 60)
print("VALIDAÇÃO COM NOVOS DADOS DE ENTRADA")
print("=" * 60)
cenarios = ['Conservador', 'Moderado', 'Otimista']
for i, (c, p) in enumerate(zip(cenarios, y_pred_novos)):
    print(f"Cenário {c:12s} (Ano {2026+i}): Previsão = {p/1e6:.2f} GW")

print("\n✅ Implementação completa!")
print(f"   Arquitetura: [8  16  12  8  1]")
print(f"   Batch size : 8")
print(f"   CV K-Fold  : K=5")
print(f"   R² Final   : {r2:.4f}")
print(f"   RMSE Final : {rmse/1e6:.3f} GW")