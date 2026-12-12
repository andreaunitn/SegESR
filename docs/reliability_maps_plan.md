# Mappe di affidabilità per la SR one-step: novità e piano di training

Stato: proposta (12 dicembre 2026). Nessun training lanciato.

## 1. Motivazione (misure del 12/12 su RealSR e DRealSR, x4)

- Sopra la Nyquist dell'LR (bande ≥ 1/8 cicli/px dell'HR) il dettaglio di tutti i modelli di diffusione
  (FreqOrtho, PiSA-SR, OSEDiff, FiDeSR, SeeSR) è quasi scorrelato dalla GT: correlazione circa 0.17/0.10 nelle
  texture e 0.32/0.22 sui bordi (bicubico 0.08).
- Su finestre 16×16, il 39% (RealSR) e il 51% (DRealSR) delle finestre di FreqOrtho ha dettaglio "inventato"
  (correlazione con la GT < 0.2). Nessun modello lo segnala.
- Con solo l'LR, il margine sulle metriche full-reference è minimo. Una manopola sulla banda più fine sposta l'LPIPS
  più di quanto distanzi i modelli SOTA, e una manopola spaziale o una fusione con un modello di fedeltà non battono
  la curva globale.
- L'affidabilità locale si può prevedere senza GT, ma non in modo banale:
  - indicatori banali (texture, bordi, energia): AUROC 0.63–0.65 cross-dataset;
  - accordo del dettaglio fra FreqOrtho e altri 4–5 modelli: AUROC 0.79–0.83 (Spearman 0.55–0.69). Funziona, ma
    richiede 5 modelli.

## 2. Lavori vicini e differenza

| Lavoro | Cosa fa | Differenza con noi |
|---|---|---|
| Adame et al., NeurIPS 2025, *SR with Guarantees via Conformalized Generative Models* | Maschera di confidenza da varianza su più campioni (SinSR), soglia calibrata con conformal risk control; errore L1 in Lab | Servono più campioni (i modelli one-step sono deterministici); nessuna rete che predica la maschera, indicata da loro come lavoro futuro; obiettivo errore pixel, non dettaglio inventato |
| Kutiel et al. 2023, *Conformal prediction masks* | Maschere continue per l'imaging medico | Garanzia contestata da Adame et al.; non è SR one-step |
| Conffusion (Horwitz & Hoshen 2022), NPPC (Nehme et al., NeurIPS 2023) | Intervalli per pixel o componenti principali della posteriore in un solo passaggio | Intervalli di intensità, non "vero o inventato"; non su SR one-step di immagini reali |
| QUSR, UGDiff, BUFF, Uncertainty-guided Perturbation | Incertezza stimata dall'LR per modulare il rumore durante la generazione | L'incertezza serve a generare, non è un output calibrato contro la GT |
| TGSR (2026) | Testa che rileva il testo allucinato dalle feature della diffusione | Solo testo |
| Adapa et al. 2024 (ensemble di ESRGAN), lavori sul telerilevamento | Spread di ensemble come proxy dell'errore | Costo di N modelli; spesso mal calibrato |

**La nostra differenza in una frase:** una mappa calibrata del *dettaglio inventato*, in un solo passaggio, per la SR
one-step deterministica, dove i metodi basati sul campionamento non si applicano. L'obiettivo distingue l'allucinazione
(dettaglio sopra la Nyquist dell'LR scorrelato dalla GT) dagli errori fotometrici che dominano l'errore pixel (il
12–17% dell'MSE sta nella banda più bassa, che anche il bicubico sbaglia). La mappa si inserisce nel framework
conforme di Adame et al. al posto della loro varianza, e così eredita le garanzie.

**Da verificare prima della submission:** testo completo di UGDiff e QUSR, Conffusion, e i lavori 2026 su
"hallucination map" e "trustworthy SR" usciti dopo questa ricerca.

## 3. Metodo v0

- **Generatore:** FreqOrtho-SR congelato, invariato.
- **Testa di affidabilità:** piccola CNN.
  - Input: LR ingrandito con bicubico e output SR (6 canali, 512×512).
  - Output: mappa a 1/16 della risoluzione (32×32), una per finestra 16×16.
  - In v1 si aggiungono le feature della UNet di FreqOrtho, sempre in un solo passaggio.
- **Obiettivo, per finestra:** ρ = correlazione fra la banda ≥ 1/8 dell'output e quella della GT.
  - Loss: BCE su "inventato" (ρ < 0.2) più regressione su ρ.
  - Si escludono le finestre con energia trascurabile nella banda alta.
- **Variante senza GT (v1):** come obiettivo l'accordo con altri modelli. Permette di addestrare su LR reali senza
  HR, ed è un possibile contributo in sé.
- **Dati:** le 17.740 coppie di LSDIR già sul cluster (`gt/`, `lr/`), con le ultime 64 tenute per la validazione.
  Bisogna prima generare gli output di FreqOrtho sugli LR di LSDIR.

## 4. Valutazione

- **Test:** RealSR, DRealSR e DIV2K, mai visti in training. Addestramento su degradazioni sintetiche, test su
  degradazioni reali.
- **Metriche della mappa:**
  - AUROC e Spearman contro ρ;
  - curve di sparsificazione: errore del dettaglio quando si scartano le finestre meno affidabili;
  - ECE.
- **Maschere conformi** (procedura di Adame et al.): dimensione della maschera a parità di α, cioè a parità di
  garanzia.
- **Baseline:**
  1. indicatori banali (circa 0.65);
  2. accordo fra 5 modelli (circa 0.81, costo 5×);
  3. varianza su più campioni di un modello stocastico (SinSR o un multi-step), cioè il σ di Adame et al.;
  4. la nostra testa.
- **Costo:** tempo di inferenza della testa contro N campioni o N modelli.

## 5. Criteri di arresto (fissati prima dei risultati)

- **Passo 1 (v0):** AUROC cross-dataset ≥ 0.80 su RealSR e DRealSR, cioè quanto l'accordo fra 5 modelli a circa 1/5
  del costo. Sotto 0.75 la direzione si ferma.
- **Passo 2:** a parità di α, maschere conformi più grandi (cioè più pixel garantiti) di quelle della varianza su
  campioni, oppure uguali a un costo molto minore.

## 6. Passi e costi

1. Output di FreqOrtho sugli LR di LSDIR: un job GPU, circa 1–2 ore. Circa 7 GB su disco.
2. Calcolo dei target ρ per finestra: CPU, offline, pochi MB.
3. Training della testa v0: un job GPU, poche ore, oppure in locale sulla GPU di WSL copiando i dati (circa 14 GB).
4. Valutazione sui test set: in locale, gli strumenti esistono già (`trust.py`, `pareto.py`).

Per il passo 1 e il passo 3 sul cluster serve un tuo ok, come sempre.

## 7. Rischi e probabilità

- **Probabilità di arrivare a un metodo pubblicabile: circa 25–30%.**
- **Rischi:**
  - una CNN piccola potrebbe non superare l'accordo fra modelli. In quel caso le feature interne della UNet (v1)
    sono il piano B;
  - il passaggio da degradazioni sintetiche a reali potrebbe abbassare l'AUROC;
  - un revisore potrebbe chiedere a cosa serve la mappa in pratica. Possibili risposte: forense, medicale,
    telerilevamento, visualizzazione all'utente, e uso della mappa per sopprimere il dettaglio inaffidabile;
  - Adame et al. è vicino: va citato e battuto sul loro stesso protocollo.
