import sys, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore')
REPO = __import__("os").path.abspath(__import__("os").path.join(__import__("os").path.dirname(__file__), "..", "..")); sys.path.insert(0, REPO)
from alignfit.atributos import atributos_completos
from alignfit.modelos import ClassificadorExercicio, ClassificadorExecucaoXGB, ModeloConformidade
from sklearn.metrics import balanced_accuracy_score, confusion_matrix

# Uso: python antes_depois_base_v3.py <keypoints_teste_externo.csv>
teste = pd.read_csv(sys.argv[1]); Xt0 = atributos_completos(teste)
NOVAS = ['paulo_S07', 'paulo_S08', 'paulo_S09', 'paulo_S10']
E = 'elevacao_lateral'

def treina(tipo, X, y, ext):
    if tipo == 'xgb': return ClassificadorExecucaoXGB(E).fit(X[~ext], y[~ext])
    c = y == 0; return ModeloConformidade(E).fit(X[c], X[c & ~ext])

linhas = []
for nome_base in ['base-v2', 'base-v3']:
    df = pd.read_csv(f"{REPO}/dados/{nome_base}.csv")
    X = atributos_completos(df); Xt = Xt0[X.columns]
    meta = df.groupby('video')[['tipo_exercicio', 'tipo_execucao', 'pessoa', 'sessao']].first().loc[X.index]
    ex = ClassificadorExercicio().fit(X, meta.tipo_exercicio.values)
    acerto_ex = (ex.predict(Xt) == E).sum()
    s = (meta.tipo_exercicio == E).values; Xe, Me = X[s], meta[s]
    y = (Me.tipo_execucao == 'errada').astype(int).values; ext = (Me.pessoa == 'externo').values
    for tipo in ['xgb', 'conf']:
        # por pessoa
        P = np.zeros(len(y), int); fb = {}
        for p in ['bruno', 'caio', 'paulo']:
            te = (Me.pessoa == p).values
            P[te] = treina(tipo, Xe[~te], y[~te], ext[~te]).predict(Xe[te]); fb[p] = balanced_accuracy_score(y[te], P[te])
        i = ~ext; cm = confusion_matrix(y[i], P[i], labels=[0, 1])
        # por sessão (deixa cada sessão da equipe de fora) — mais folds, menos dependente de 1 pessoa
        Ps = np.zeros(len(y), int)
        for ses in Me.sessao[~ext].unique():
            te = (Me.sessao == ses).values
            Ps[te] = treina(tipo, Xe[~te], y[~te], ext[~te]).predict(Xe[te])
        cms = confusion_matrix(y[i], Ps[i], labels=[0, 1])
        final = treina(tipo, Xe, y, ext); pt = final.predict(Xt)
        linhas.append(dict(base=nome_base, modelo={'xgb': 'XGBoost', 'conf': 'Conformidade'}[tipo],
            bruno=fb['bruno'], caio=fb['caio'], paulo=fb['paulo'], media_pessoa=np.mean(list(fb.values())),
            err_det_pessoa=f"{cm[1,1]}/{cm[1].sum()}", cor_ac_pessoa=f"{cm[0,0]}/{cm[0].sum()}",
            bal_sessao=balanced_accuracy_score(y[i], Ps[i]), err_det_sessao=f"{cms[1,1]}/{cms[1].sum()}", cor_ac_sessao=f"{cms[0,0]}/{cms[0].sum()}",
            teste_ex=f"{acerto_ex}/11", teste_corretas=f"{(pt == 0).sum()}/11",
            vids=''.join('✓' if v == 0 else '✗' for v in pt)))
R = pd.DataFrame(linhas)
pd.set_option('display.width', 300); pd.set_option('display.max_columns', 30)
print(R.to_string(index=False, float_format=lambda v: f'{v:.1%}'))
