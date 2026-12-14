# Autonomiczny robot-kurier z zarządzaniem energią

Projekt realizowany w ramach przedmiotu Uczenie się ze wzmocnieniem (WEiI PRz). Celem agenta jest nawigacja po dwuwymiarowej siatce, podniesienie paczki i dostarczenie jej do punktu docelowego przed wyczerpaniem baterii, z wykorzystaniem stacji ładowania.

## Struktura projektu
* `src/env.py` – implementacja środowiska siatkowego (`CourierEnv`)
* `src/baseline.py` – agent bazowy (losowy) i skrypt ewaluacji
* `results/` – zapisane wyniki eksperymentów
* `raport_latex/` – sprawozdanie z projektu w LaTeX
* `requirements.txt` – lista wymaganych bibliotek

## Instrukcja uruchomienia

1. Zainstaluj wymagane biblioteki:
   ```bash
   py -m pip install -r requirements.txt
