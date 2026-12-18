# Autonomiczny robot-kurier z zarządzaniem energią


## Struktura projektu
* `src/env.py` – implementacja środowiska siatkowego (`CourierEnv`)
* `src/test_env.py` – testy przypadków brzegowych środowiska
* `src/baseline.py` – agent bazowy (`RandomAgent`) i skrypt ewaluacji
* `src/q_learning.py` – pierwsza wersja agenta uczącego się (tablicowy Q-learning)
* `results/` – zapisane wyniki eksperymentów (JSON)
* `raport_latex/` – sprawozdanie z projektu w LaTeX
* `requirements.txt` – lista wymaganych bibliotek

## Instrukcja uruchomienia

1. Zainstaluj wymagane biblioteki:
   ```bash
   py -m pip install -r requirements.txt
