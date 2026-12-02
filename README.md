# Fine-tuning klasifikačných modelov na detekciu AI-generovaných účtov na sieti X alebo inej sociálnej sieti

*Fine-Tuning Classification Models to Detect Generative LLM Persona Accounts on X (or other social media site)*

| | |
|---|---|
| **Číslo práce** | 85079 |
| **Druh** | SP |
| **Akademický rok** | 2026/2027 |
| **Vedúci** | Ing. Viliam Balara, PhD. |
| **Študent** | Juraj Mráz |
| **Pracovisko** | ÚUI FEI TUKE |

## Abstrakt

Projekt skúma, či sa dá automaticky rozpoznať, že za účtom alebo textom na sociálnej sieti nestojí človek. Riešia sa dve úlohy: **detekcia bot účtov** (dataset Cresci-17) podľa údajov o účte a textov jeho tweetov a **detekcia AI-generovaných textov** (dataset Unmasking the Imposters). Porovnávajú sa klasické modely strojového učenia (Logistic Regression, Random Forest, SVM, XGBoost) s fine-tuningom transformerových modelov (DistilBERT / RoBERTa) pomocou metrík Accuracy, Precision, Recall a F1-score. Pri AI textoch sa navyše testuje generalizácia: model sa trénuje na textoch jedného AI generátora a testuje na inom. Výsledky sú doplnené jednoduchou aplikáciou v Streamlite.

## Štruktúra repozitára

| Cesta | Obsah |
|---|---|
| `README.md` | tento súbor – všetky informácie o projekte |
| `requirements.txt` | zoznam knižníc potrebných na spustenie projektu |
| `src/` | zdrojový kód, notebooky, dáta, modely a výsledky (podrobnosti nižšie) |
| `doc/` | technická dokumentácia (zápisník z práce, report) |

Obsah `src/`:

| Cesta | Obsah |
|---|---|
| `src/data/raw/` | surové datasety (nie sú v gite, pozri "Veľké súbory a datasety") |
| `src/data/processed/` | pripravené súbory (`cresci_prepared.csv`, `unmasking_clean.csv`) |
| `src/notebooks/` | `01` explorácia dát, `02` detekcia botov, `03` detekcia AI textov, `04` cross-model test |
| `src/prepare_cresci.py` | príprava datasetu Cresci-17 |
| `src/evaluation.py` | spoločné funkcie na metriky a confusion matrix |
| `src/models/` | uložené natrénované modely (nie sú v gite) |
| `src/app/` | Streamlit aplikácia |
| `src/results/` | tabuľky s metrikami a grafy |

## Datasety

### Cresci-17 (boty)

Zdroj: [Kaggle – cresci-2017](https://www.kaggle.com/datasets/hashemalsalmi/cresci-2017). Používame kategórie `genuine_accounts` (človek) a `social_spambots_1` (bot). Tweety sú pre každý účet spojené do jedného textu (najviac 20 tweetov na účet).

| Trieda | Počet účtov |
| --- | --- |
| Človek | 1 083 |
| Bot | 991 |

Z 3 474 ľudských účtov mali dostupné tweety len 1 083 (súbor s tweetmi bol pri exporte neúplný), ostatné sme vyradili. Rozdelenie train/val/test (70/15/15) sa robí **po účtoch**, aby sa tweety jedného účtu nedostali do trénovacej aj testovacej časti.

### Unmasking the Imposters (AI vs. človek)

Zdroj: [Hugging Face – redasers/Unmasking-the-Imposters](https://huggingface.co/datasets/redasers/Unmasking-the-Imposters/tree/main). Texty generované 9 AI modelmi (gpt4o, Mistral-7B-Instruct-v0.2, Meta-Llama-3-8B-Instruct, Qwen2-7B-Instruct, Hermes-2-Pro-Llama-3-8B, OpenHermes-2.5-Mistral-7B, dolphin-2.8-mistral-7b-v02, dolphin-2.9-llama3-8b, dolphin-2.9.2-qwen2-7b) a rovnaké ľudské texty. Pre každý model: train 3 544 + 3 544, val 443 + 443, test 443 + 443 (človek + AI). Používa sa pôvodné rozdelenie. Po vyčistení duplicít a prekryvov medzi splitmi ostalo 79 176 z 79 740 riadkov.

## Modely a metódy

*Doplniť po dokončení experimentov.*

| Model | Typ | Vstup |
| --- | --- | --- |
| Logistic Regression | klasický ML | TF-IDF / metadáta |
| Random Forest | klasický ML | metadáta / TF-IDF |
| Lineárny SVM | klasický ML | TF-IDF |
| XGBoost | gradient boosting | metadáta / TF-IDF |
| DistilBERT / RoBERTa | transformer (fine-tuning) | text |

Pri botoch sa porovnáva: iba metadáta, iba text, metadáta a text spolu. Pri AI texte navyše cross-model test.

**Metriky:** Accuracy, Precision, Recall, F1-score (pozitívna trieda: bot, resp. AI) a confusion matrix. Model sa vyberá podľa F1 na validačnej množine, výsledky sa uvádzajú na testovacej.

## Výsledky

*Doplniť zo súborov `src/results/bot_results.csv` a `src/results/ai_text_results.csv`.*

### Detekcia botov (test)

| Experiment | Accuracy | Precision | Recall | F1 |
| --- | --- | --- | --- | --- |
| | | | | |

### Detekcia AI textov (test)

| Experiment | Accuracy | Precision | Recall | F1 |
| --- | --- | --- | --- | --- |
| | | | | |

### Cross-model test

| Tréning na | Testovanie na | Accuracy | F1 |
| --- | --- | --- | --- |
| | | | |

### Obmedzenia

- Cresci-17: len jeden typ botov (`social_spambots_1`), model sa učí rozpoznať práve túto skupinu.
- Cresci-17: ľudské účty sú podskupina (1 083 z 3 474), mierne aktívnejšia než zvyšok.
- Unmasking: ľudské texty sú vo všetkých modeloch rovnaké, líšia sa len AI texty.

## Návod na spustenie a použitie

1. Stiahni repozitár a vytvor prostredie (odporúčaný Python 3.10+):

```bash
git clone https://gitlab.uui.fei.tuke.sk/studentprojects/2026/bp/fine-tuning-klasifikacnych-modelov-na-detekciu-ai-generovanych-uctov-na-sieti-x.git
cd fine-tuning-klasifikacnych-modelov-na-detekciu-ai-generovanych-uctov-na-sieti-x
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

2. Stiahni datasety podľa časti "Veľké súbory a datasety" nižšie a ulož ich do `src/data/raw/`.
3. Priprav dáta: spusti `python src/prepare_cresci.py` (vytvorí `src/data/processed/cresci_prepared.csv`). Pripravený `unmasking_clean.csv` vznikne podľa postupu v notebooku `01_exploracia_dat.ipynb`.
4. Notebooky v `src/notebooks/` spúšťaj v poradí `01` až `04`.
5. Aplikácia: `streamlit run src/app/app.py`

Transformery sa pohodlne trénujú na GPU (napr. Google Colab alebo Kaggle).

## Príručky a podporné dokumenty

Technická dokumentácia a zápisník z práce sú v priečinku `doc/`.

## Referencie

1. Cresci-17 dataset: https://www.kaggle.com/datasets/hashemalsalmi/cresci-2017
2. Unmasking the Imposters dataset: https://huggingface.co/datasets/redasers/Unmasking-the-Imposters
3. *Doplniť ďalšiu použitú literatúru (články k datasetom, DistilBERT, RoBERTa a pod.).*

## Veľké súbory a datasety

Veľké súbory a datasety **nenahrávajte do gitu** (bežné formáty sú v `.gitignore`).
Do repozitára patrí len skript alebo návod, ako ich získať, prípadne malá ukážková vzorka. Datasety sa preto sťahujú ručne:

### Cresci-17 (Kaggle)

1. Otvor [stránku datasetu na Kaggle](https://www.kaggle.com/datasets/hashemalsalmi/cresci-2017?resource=download).
2. **Prihlás sa** (alebo si vytvor účet), bez toho sa sťahovanie nespustí.
3. Stiahni dataset a rozbaľ ho.
4. Do `src/data/raw/cresci-2017/` skopíruj priečinky `genuine_accounts` a `social_spambots_1`, každý so súbormi `users.csv` a `tweets.csv`. Ostatné priečinky z archívu nie sú potrebné.

### Unmasking the Imposters (Hugging Face)

1. Otvor [stránku datasetu na Hugging Face](https://huggingface.co/datasets/redasers/Unmasking-the-Imposters/tree/main) (záložka Files and versions).
2. Dataset sa nedá stiahnuť naraz. Pre každý z 9 AI modelov otvor jeho priečinok a stiahni jednotlivé súbory (`train`, `val`, `test`) po jednom cez tlačidlo na stiahnutie pri súbore.
3. Ulož ich do `src/data/raw/Unmasking-The-Imposters/<názov_modelu>/`, rovnakú štruktúru priečinkov zachovaj ako na Hugging Face.
