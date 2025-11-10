# Riconoscimento Emozioni di Gruppo (GER) con VLM

Questo repository contiene il codice Python sviluppato per la tesi di laurea sulla **Group Emotion Recognition (GER)** tramite **Vision Language Models (VLM)**. Il lavoro confronta diverse architetture VLM e due principali metodologie di analisi: Olistica e Composizionale.

---

##  Informazioni sul Progetto

L'obiettivo di questo lavoro è investigare l'efficacia dei moderni Vision Language Models (VLM) nel compito di Group Emotion Recognition (GER), superando i limiti degli approcci classici.

Il progetto confronta due metodologie di analisi principali:

1. **Approccio Olistico:** Il VLM analizza l'intera immagine (contesto + soggetti) per inferire l'emozione collettiva.
2. **Approccio Composizionale:** Il VLM analizza i singoli volti rilevati nella scena, e un'emozione di gruppo viene poi aggregata (es. voto di maggioranza).

Sono stati testati sei diversi VLM open-source per valutarne le performance e l'efficienza. L'analisi quantitativa ha dimostrato che l'**approccio Olistico** è significativamente superiore sia in termini di accuratezza che di efficienza computazionale.

---

## Risultati: Confronto VLM (Approccio Olistico)

I seguenti risultati sono stati ottenuti utilizzando l'approccio Olistico, che si è dimostrato il più performante ed efficiente.

### Efficienza Computazionale (Tempo di Inferenza)

La tabella seguente mostra il tempo medio di inferenza per frame per ciascun modello testato.

| Modello | Parametri | Tempo Medio (s/frame) |
| :--- | :---: | :---: |
| PaliGemma2 | 3B | 0.97 |
| Moondream2 | 2B | 2.16 |
| LLaVA 1.6 | 7B | 8.75 |
| InternVL3 | 8B | 12.45 |
| MiniCPM 4.5 | 8B | 21.88 |
| GLM 4.1 | 9B | 70.89 |


### Accuratezza della Classificazione (Subset Accuracy)


| Modello | Parametri | Subset Accuracy |
| :--- | :---: | :---: |
| LLaVA 1.6 | 7B | 0.86 |
| MiniCPM 4.5 | 8B | 0.84 |
| GLM 4.1 | 9B | 0.80 |
| InternVL3 | 8B | 0.63 |
| PaliGemma2 | 3B | 0.57 |
| Moondream2 | 2B | 0.54 |


---

## Descrizione degli Script


### 1. Pipeline Olistico (`LLaVA_Holistic_GER.ipynb`)

Questo script implementa l'approccio "top-down". Analizza l'intero frame video in un unico passaggio, fornendolo al VLM per ottenere una valutazione contestuale dell'emozione di gruppo.

### 2. Pipeline Composizionale (`LLaVA_Compositional_GER.ipynb`)

Questo script implementa l'approccio "bottom-up". Utilizza `MediaPipe` per rilevare tutti i volti, ritaglia ogni volto, ed esegue un'inferenza VLM su *ciascun* volto. I risultati individuali vengono poi aggregati (tramite voto di maggioranza) per determinare l'emozione di gruppo.

### 3. Pipeline Real-Time (`Real_Time_GER.py`)

Questo è un prototipo che utilizza un'architettura multi-thread per eseguire l'analisi VLM su un flusso video live (webcam). Un thread gestisce l'acquisizione e la visualizzazione fluida del video, mentre un thread "pensatore" esegue la (lenta) inferenza VLM in background, aggiornando l'emozione rilevata in modo asincrono .

---
