# Rozpoznawanie Cyfr Pisanych Odręcznie (MNIST)

Aplikacja w języku Python, która wykorzystuje konwolucyjną sieć neuronową (CNN) do rozpoznawania cyfr (0-9) z obrazów. Projekt demonstruje cały cykl życia modelu uczenia maszynowego: od treningu na standardowym zbiorze danych, przez zapis i wczytywanie modelu, aż po interaktywne przewidywanie na podstawie danych od użytkownika.

W repozytorium znajduje się już plik z wytrenowaną siecią.
## Główne Funkcje

-   **Trenowanie modelu**: Sieć neuronowa jest trenowana na zbiorze danych MNIST, zawierającym 70 000 przykładów odręcznie pisanych cyfr.
-   **Zapis i wczytywanie modelu**: Po pierwszym treningu model jest automatycznie zapisywany do pliku `mnist_model.keras`. Przy kolejnych uruchomieniach jest on wczytywany, co eliminuje potrzebę ponownego trenowania.
-   **Interaktywne przewidywanie**: Użytkownik może podać ścieżkę do własnego pliku graficznego, a program spróbuje odgadnąć, jaka cyfra się na nim znajduje.
-   **Przetwarzanie obrazu**: Obrazy dostarczone przez użytkownika są automatycznie konwertowane do formatu wymaganego przez model (rozmiar 28x28, skala szarości, normalizacja).

## Użyte Technologie

-   **Python 3**
-   **TensorFlow / Keras**: Do budowy, treningu i wykorzystania sieci neuronowej.
-   **NumPy**: Do operacji numerycznych na danych obrazu.
-   **Pillow (PIL)**: Do wczytywania i przetwarzania plików graficznych od użytkownika.
-   **Matplotlib**: Do wizualizacji wyników.

## Instalacja

1.  Sklonuj repozytorium na swój lokalny dysk:
    ```sh
    git clone <adres-twojego-repozytorium>
    cd <nazwa-folderu>
    ```

2.  Zainstaluj wymagane biblioteki. Zalecane jest użycie wirtualnego środowiska.
    ```sh
    pip install tensorflow numpy matplotlib pillow
    ```

## Użytkowanie

1.  Uruchom główny skrypt z terminala:
    ```sh
    python main.py
    ```

2.  **Pierwsze uruchomienie (trening)**:
    -   Przy pierwszym uruchomieniu skrypt wykryje, że nie ma zapisanego modelu.
    -   Automatycznie rozpocznie się proces treningu, który może potrwać kilka minut.
    -   Po zakończeniu wytrenowany model zostanie zapisany jako `mnist_model.keras`.

3.  **Kolejne uruchomienia**:
    -   Skrypt wczyta zapisany model, pomijając trening.
    -   Program od razu przejdzie do trybu interaktywnego.

4.  **Zgadywanie cyfry z obrazu**:
    -   W konsoli pojawi się prośba o podanie ścieżki do pliku z obrazem.
    -   Wpisz pełną ścieżkę do pliku (np. `C:\Users\TwojaNazwa\Desktop\cyfra.png`) i naciśnij Enter.
    -   Program wyświetli przewidywaną cyfrę oraz przetworzony obraz.
    -   Aby zakończyć, wpisz `wyjdz`, `exit` lub `q`.

### Jak przygotować obraz do testowania?

Aby uzyskać najlepsze wyniki, przygotuj obraz zgodnie z poniższymi wskazówkami:

-   Użyj programu graficznego (np. Paint, GIMP).
-   Ustaw **białe tło** i rysuj **czarną** (lub ciemną), stosunkowo grubą linią.
-   Narysuj pojedynczą cyfrę na środku obrazu.
-   Zapisz plik w formacie `.png` lub `.jpg`.
