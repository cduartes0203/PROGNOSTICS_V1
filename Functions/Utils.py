
import numpy as np
import pandas as pd
import pickle

from scipy.stats import entropy
from scipy.signal import hilbert
import os
import re
import scipy.stats as stats
import math
from scipy import signal
from scipy.signal import savgol_filter
from scipy.ndimage import gaussian_filter1d, median_filter
from collections import Counter
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

fs=32000

def ReadDf(path,type_='csv'):
    """
        Read a dataframe from a path.
        
        Parameters:
        -----------
        path : file path.

    """
    if type_== 'csv':return pd.read_csv(path)
    elif type_== 'excel':return pd.read_excel(path)

def FolderFiles(path):
    """
        Read the files/folder inside a folder.
        
        Parameters:
        -----------
        path : folder path.

    """
    files_ = os.listdir(path)
    return files_

def NormalizeSeries(x,lB=None,uB=None):
    if lB is None: lB = np.min(x)
    if uB is None: uB = np.max(x)

    xNorm = ((x-lB)/(uB - lB))
    return xNorm


# filters ###############################################################################################################################


def exponential_moving_average(data, alpha=0.3):
    ema = [data.iloc[0]]  # Start with the first value
    for i in range(1, len(data)):
        ema.append(alpha * data.iloc[i] + (1 - alpha) * ema[i-1])
    return pd.Series(ema, index=data.index)

def exponential_moving_average_df(df, alpha=0.3):
    ema_df = df.copy()
    for col in df.columns:
        ema_df[col] = exponential_moving_average(df[col], alpha)
    return ema_df


# metrics ########################################################################################################################


import numpy as np


def calculate_correlation(column):
    f = np.array(column)
    t = np.array([(i+1) for i in range(len(f))])
    num = sum([
        abs((f[i] - f.mean()) * (t[i] - t.mean())) for i in range(len(f))
    ])
    den = math.sqrt(sum([(f[i] - f.mean())**2 for i in range(len(f))]) * sum([(t[i] - t.mean())**2 for i in range(len(t))]))

    if den == 0:
        return 0
    if num == 0:
        return 0
    else:
        return num/den


def calculate_monotonicity(column):
    # Calculate the difference between consecutive elements
    diffs = np.diff(column)

    # Count positive, negative, and zero differences
    positive_diffs = np.sum(diffs > 0)
    negative_diffs = np.sum(diffs < 0)
    total_diffs = len(diffs)
    
    if total_diffs == 0:
        return 0  # Handle case of single element or empty column
    
    # Calculate monotonicity score as a normalized value between -1 and 1
    monotonicity_score = abs((positive_diffs - negative_diffs) / total_diffs)
    
    return monotonicity_score


def calculate_trendability(x):
    t = np.array([i+1 for i in range(len(x))])

    K = len(x)
    s_xt = np.sum(x*t)
    s_x = np.sum(x)
    s_x2 = np.sum(x**2)
    s_t = np.sum(t)
    s_t2 = np.sum(t**2)
    
    n = (K*s_xt) -(s_x*s_t)
    if n == 0:
        return 0
    
    d =math.sqrt(((K*s_x2)-(s_x**2))*((K*s_t2)-(s_t**2)))
    
    if d == 0:
        return 0
    
    return (n/d)


# dataframe ###############################################################################################################################


def normalize_df(df, lB=0, uB=1):
    for col in df.columns:
        df[col] = NormalizeSeries(df[col], lB, uB)
    return df

# filters ###############################################################################################################################

def dfMovingAvg(df, window_size):

    return df.apply(lambda col: np.convolve(col, np.ones(window_size) / window_size, mode='same'))

def ExpMovAvg(data, alpha=0.3):
    ema = [data.iloc[0]]  # Start with the first value
    for i in range(1, len(data)):
        ema.append(alpha * data.iloc[i] + (1 - alpha) * ema[i-1])
    return pd.Series(ema, index=data.index)

def dfExpMovAvg(df, alpha=0.3):
    ema_df = df.copy()
    for col in df.columns:
        ema_df[col] = ExpMovAvg(df[col], alpha)
    return ema_df


'''def related_similarity(x, y):
    num, aux1, aux2 = 0, 0, 0
    for i in range(len(x)):
        num = num + (x[i] - np.mean(x)) * (y[i] - np.mean(y))
        aux1 = aux1 + (x[i] - np.mean(x)) **2 
        aux2 = aux2 + (y[i] - np.mean(y)) **2
    return abs(num)/math.sqrt(aux1*aux2)'''


  #return freq_shft, fft_shft_abs


# envelope ########################################################################################################################

def envelope(signal, rate):
  signal = signal-np.mean(signal)
  amplitude_envelope = np.abs(hilbert(signal))
  amplitude_envelope = amplitude_envelope - np.mean(amplitude_envelope)
  fft_hilbert = np.fft.fftshift(2.0 * np.abs(np.fft.fft(amplitude_envelope) / np.size(np.fft.fft(amplitude_envelope))))
  freq_hilbert = np.fft.fftshift(np.fft.fftfreq(np.size(fft_hilbert), 1/rate))
  #return freq_hilbert[(freq_hilbert>=0) & (freq_hilbert<=rate/2)], fft_hilbert[(freq_hilbert>=0) & (freq_hilbert<=rate/2)]  
  return freq_hilbert[(freq_hilbert>=0) & (freq_hilbert<=rate/2)], fft_hilbert[(freq_hilbert>=0) & (freq_hilbert<=rate/2)]  


def df_env(df,rate):
    env = pd.DataFrame()
    for i in range(len(df.columns)):
        freq_shft, fft_shft_abs = envelope(df.iloc[:,i], rate)
        env.insert(i, f'Mode_{i}',fft_shft_abs)

    env.insert(0, 'FREQ',freq_shft)
  
    return env


# PCA ########################################################################################################################


def WindowDSI(df, w):
    '''
    Janela de valores passados de cada atributo do DSI.
    Linha k (k = w-1, ..., n-1) = [a_{k-w+1}, b_{k-w+1}, ..., a_k, b_k, ...]: as w últimas amostras do DSI
    concatenadas em ordem temporal (da mais antiga à mais recente), cada uma com todos os atributos.
    Ex. (w = 2): [[a1,b1,c1],[a2,b2,c2],[a3,b3,c3]] -> [[a1,b1,c1,a2,b2,c2],[a2,b2,c2,a3,b3,c3]]

    df: DataFrame (ou array 2D) com uma amostra por linha. w: comprimento da janela (1 <= w <= nº de linhas).
    Retorna um DataFrame com n-w+1 linhas e (nº de colunas)*w colunas, nomeadas '<col>_t-<j>' (t-0 = mais recente),
    indexado pelo índice da amostra mais recente de cada janela. w = 1 devolve uma cópia de df.
    '''
    df = pd.DataFrame(df)
    w = int(w)
    if not 1 <= w <= len(df): raise ValueError(f'w deve estar entre 1 e {len(df)} (nº de linhas).')
    vals = df.to_numpy()
    win = np.lib.stride_tricks.sliding_window_view(vals, w, axis=0)   # (n-w+1, nº de colunas, w)
    win = win.transpose(0, 2, 1)                                        # (n-w+1, w, nº de colunas): ordem temporal
    cols = [f'{c}_t-{w-1-j}' for j in range(w) for c in df.columns]
    return pd.DataFrame(win.reshape(len(win), -1), index=df.index[w-1:], columns=cols)


def PrepareData(df_RS, df_HI, w=1, nI=1, nO=1, mO=0):
    '''
    Prepara e alinha no tempo as amostras do DSI (granulação) e do HI (entrada/saída das RNNs).

    Para cada instante k válido (k = k0, ..., K-1-nO, com k0 = max(w, nI, mO) - 1):
        X_k = [a_{k-w+1}, b_{k-w+1}, ..., a_k, b_k, ...]       janela de w amostras do DSI (WindowDSI, ordem temporal)
        Y_k = [h_{k-nI+1}, ..., h_k]                            nI valores passados do HI (entrada das RNNs)
        Z_k = [h_{k-mO+1}, ..., h_k, h_{k+1}, ..., h_{k+nO}]    mO valores passados (incluindo h_k) + nO futuros
    O valor um passo à frente h_{k+1} está sempre na coordenada mO de Z_k (eRNN.n = nPast = mO).
    Ex. (w=2, nI=4, nO=2, mO=2): X_k = [a_{k-1},b_{k-1},a_k,b_k], Y_k = [h_{k-3},...,h_k], Z_k = [h_{k-1},h_k,h_{k+1},h_{k+2}]

    Parâmetros:
        df_RS : DSI (DataFrame ou array 2D, K x nº de atributos), uma amostra por linha.
        df_HI : HI (DataFrame/Series/array com K valores).
        w     : comprimento da janela do DSI (w >= 1).
        nI    : nº de valores passados do HI em Y_k (nI >= 1).
        nO    : nº de valores futuros do HI em Z_k (nO >= 1).
        mO    : nº de valores passados do HI em Z_k, incluindo h_k (mO >= 0).
    Retorna:
        X, Y, Z : np.ndarray (mesmo nº de linhas F), linha j = instante kX[j]
        kX      : np.ndarray com os instantes k (posição da amostra em df_RS/df_HI) de cada linha
    '''
    w, nI, nO, mO = int(w), int(nI), int(nO), int(mO)
    if w < 1 or nI < 1 or nO < 1 or mO < 0:
        raise ValueError('Requer w >= 1, nI >= 1, nO >= 1 e mO >= 0.')
    ST = np.asarray(df_HI, dtype=float).ravel()
    RS = np.asarray(df_RS, dtype=float)
    if RS.ndim == 1: RS = RS.reshape(-1, 1)
    K = len(ST)
    if len(RS) != K:
        raise ValueError(f'RS ({len(RS)} amostras) e HI ({K} amostras) devem ter o mesmo comprimento.')

    k0, k1 = max(w, nI, mO) - 1, K - 1 - nO
    if k0 > k1:
        raise ValueError(f'Série temporal muito curta ({K} amostras) para w={w}, nI={nI}, nO={nO}, mO={mO}.')
    kX = np.arange(k0, k1 + 1)

    DSI = WindowDSI(pd.DataFrame(RS), w).to_numpy()            # linha r = instante r + w - 1
    X = DSI[kX - (w - 1)]
    Y = np.array([ST[k - nI + 1 : k + 1] for k in kX])
    Z = np.array([ST[k - mO + 1 : k + nO + 1] for k in kX])
    return X, Y, Z, kX

def ParseParams(params):
    '''
    Normaliza a lista de parâmetros do modelo para [m, nI, nR, nO, mO, N1, N2, N3, τ, act]
    (nO = nº de valores futuros de Z_k, mO = nº de valores passados de Z_k, incluindo h_k).
    Aceita também o formato antigo de 11 itens [m, nI, nR, nO, mO, N1, N2, N3, τ, mode, act]:
        mode = 'ahead'/1 -> nO e mO mantidos;
        mode = 'past'/0  -> Z_k = [h_{k-nO+2}, ..., h_{k+1}] equivale a nO = 1 futuro e mO = nO - 1 passados.
    nR em texto (ex.: '[70]', como nas tabelas Optimization.csv) é convertido em lista.
    '''
    import ast
    p = list(params)
    if len(p) == 12:
        m, nI, nR, nO, mO, N1, N2, N3, tau, mode, act, w = p
        if mode in ('past', 0): nO, mO = 1, int(nO) - 1
    elif len(p) == 11:
        m, nI, nR, nO, mO, N1, N2, N3, tau, act, w = p
    else:
        raise ValueError('params deve ter 10 itens [m,nI,nR,nO,mO,N1,N2,N3,τ,act,w] (ou 11 no formato antigo, com mode).')
    if isinstance(nR, str): nR = ast.literal_eval(nR)
    nR = [int(n) for n in np.atleast_1d(nR)]
    return [float(m), int(nI), nR, int(nO), int(mO), N1, N2, N3, tau, int(act), w]

# Monotonic Dec ########################################################################################################################

def MonotonaDecr(df, cols=None, s=0, inplace=False):
    '''Força cada coluna a ser não crescente a partir da linha s: se o valor da linha k for maior
    que o da linha k-1, a linha k recebe o valor da linha k-1. Equivale ao mínimo cumulativo.

    df     : DataFrame ou Series.
    cols   : coluna (str) ou lista de colunas. None = todas as numéricas; as demais ficam intactas.
    s      : primeira linha que PODE ser alterada (posicional, 0 = primeira). As linhas 0..s-1 ficam
             como estão e a linha s-1 serve de referência inicial para a linha s. s <= 1 ajusta tudo
             (a linha 0 nunca muda, por não ter k-1); s >= len(df) não altera nada.
    inplace: True altera df; False (padrão) devolve uma cópia.

    NaN é preservado na posição e NÃO interrompe o mínimo corrente.
    '''
    if isinstance(df, pd.Series):
        out = df if inplace else df.copy()
        i0 = min(max(int(s) - 1, 0), len(out))                  # s-1 entra como referência
        if i0 < len(out) - 1:
            out.iloc[i0:] = out.iloc[i0:].cummin()
        return out

    out = df if inplace else df.copy()
    if cols is None:
        cols = list(out.select_dtypes(include=[np.number]).columns)
    elif isinstance(cols, str):
        cols = [cols]
    else:
        cols = list(cols)
    i0 = min(max(int(s) - 1, 0), len(out))
    if not cols or i0 >= len(out) - 1:
        return out
    jj = [out.columns.get_loc(c) for c in cols]                 # iloc: imune a índice duplicado
    out.iloc[i0:, jj] = out[cols].iloc[i0:].cummin().to_numpy()
    return out

# Monotonic Smooth ########################################################################################################################

def _Pava(y):
    '''PAVA (pool adjacent violators): série não crescente mais próxima de y em mínimos quadrados.
    Cada corrida de violações é substituída pela sua MÉDIA (ponderada pelo tamanho do bloco). O(n).'''
    y = np.asarray(y, dtype=float)
    n = y.size
    if n < 2:
        return y.astype(float).copy()
    val = np.empty(n); wgt = np.empty(n); ini = np.empty(n, dtype=np.intp)
    j = -1
    for i in range(n):
        j += 1
        val[j] = y[i]; wgt[j] = 1.0; ini[j] = i
        while j > 0 and val[j - 1] < val[j]:                    # bloco anterior menor: viola
            w = wgt[j - 1] + wgt[j]
            val[j - 1] = (wgt[j - 1] * val[j - 1] + wgt[j] * val[j]) / w
            wgt[j - 1] = w
            j -= 1
    out = np.empty(n)
    for b in range(j + 1):
        out[ini[b]:(ini[b + 1] if b < j else n)] = val[b]
    return out


def _SuaveSeg(z, delta, mode, teto):
    '''Ajusta o segmento z. teto = limite superior para z[0] (np.inf se livre).'''
    k = np.arange(z.size, dtype=float)
    if mode == 'iso':
        u = _Pava(z + delta * k)                                # v[k] <= v[k-1]-delta <=> v+delta*k não cresce
        if np.isfinite(teto):
            u = np.minimum(u, teto)                             # isotônica com limite = isotônica truncada
        return u - delta * k
    if mode == 'rate':
        o = z.copy()
        if np.isfinite(teto):
            o[0] = min(o[0], teto)
        for i in range(1, o.size):
            taxa = max((o[0] - o[i - 1]) / i, delta)             # queda média do prefixo
            o[i] = min(o[i], o[i - 1] - taxa)
        return o
    raise ValueError(f"mode deve ser 'iso' ou 'rate', não {mode!r}")


def _Suave(v, s, delta, mode):
    v = np.asarray(v, dtype=float)
    out = v.copy()
    i0 = min(max(int(s), 0), v.size)
    seg = np.arange(i0, v.size)
    ok = seg[np.isfinite(v[seg])]                               # NaN permanece onde está
    if ok.size < 1:
        return out
    teto = np.inf
    if i0 > 0:
        ant = np.flatnonzero(np.isfinite(v[:i0]))               # último válido antes de s: limita a linha s
        if ant.size:
            teto = v[ant[-1]] - delta
    if ok.size < 2 and not np.isfinite(teto):
        return out
    out[ok] = _SuaveSeg(v[ok], delta, mode, teto)
    return out


def MonotonaSuave(df, cols=None, s=0, mode='iso', delta=0.0, inplace=False):
    '''Torna cada coluna não crescente SEM achatar no valor anterior (ao contrário de MonotonaDecr).

    df     : DataFrame ou Series.
    cols   : coluna (str) ou lista. None = todas as numéricas; as demais ficam intactas.
    s      : primeira linha que pode ser alterada (posicional). As linhas 0..s-1 ficam como estão e o
             último valor válido antes de s limita a linha s. s >= len(df) não altera nada.
    mode   : 'iso'  regressão isotônica (PAVA): substitui cada corrida de violações pela MÉDIA do bloco.
                    É a série não crescente mais próxima da original em mínimos quadrados e preserva a
                    soma. NÃO é causal: usa a série inteira.
             'rate' causal: v[k] = min(v[k], v[k-1] - taxa média de queda do prefixo).
    delta  : queda mínima por passo. 0 (padrão) permite platôs; delta > 0 força decrescimento ESTRITO,
             com v[k] <= v[k-1] - delta.
    inplace: True altera df; False (padrão) devolve uma cópia.

    NaN é preservado na posição e não entra no ajuste.
    '''
    if isinstance(df, pd.Series):
        out = df if inplace else df.copy()
        out.iloc[:] = _Suave(out.to_numpy(), s, delta, mode)
        return out
    out = df if inplace else df.copy()
    if cols is None:
        cols = list(out.select_dtypes(include=[np.number]).columns)
    elif isinstance(cols, str):
        cols = [cols]
    else:
        cols = list(cols)
    for c in cols:
        out.iloc[:, out.columns.get_loc(c)] = _Suave(out[c].to_numpy(), s, delta, mode)
    return out
