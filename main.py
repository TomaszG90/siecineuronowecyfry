import random
import os
from tensorflow import keras
import numpy as np
import matplotlib.pyplot as plt

# Sprawdzenie, czy biblioteka Pillow jest zainstalowana
try:
    from PIL import Image, ImageOps
except ImportError:
    print("Biblioteka Pillow nie jest zainstalowana.")
    print("Aby korzystać z funkcji przewidywania na własnych obrazach, zainstaluj ją:")
    print("pip install Pillow")
    exit()

# Nazwa pliku do zapisu/odczytu modelu
MODEL_FILE = "mnist_model.keras"

# --- Funkcja do przetwarzania i przewidywania na obrazie użytkownika ---
def predict_user_image(model, image_path):
    """Wczytuje, przetwarza i przewiduje cyfrę z obrazu dostarczonego przez użytkownika."""
    try:
        # 1. Wczytanie obrazu
        img = Image.open(image_path)

        # 2. Konwersja do skali szarości
        img = img.convert('L')

        # 3. Inwersja kolorów (model trenowany na białych cyfrach, czarnym tle)
        img = ImageOps.invert(img)

        # 4. Zmiana rozmiaru do 28x28 pikseli
        img = img.resize((28, 28))

        # 5. Konwersja obrazu do tablicy numpy
        img_array = np.array(img)

        # 6. Normalizacja
        img_array = img_array.astype("float32") / 255.0

        # 7. Zmiana kształtu dla modelu: (1, 28, 28, 1)
        img_array = np.expand_dims(img_array, -1)
        img_array = np.expand_dims(img_array, 0)

        # 8. Przewidywanie
        predictions = model.predict(img_array)
        predicted_digit = np.argmax(predictions[0])

        # 9. Wyświetlenie wyniku
        print(f"\nPrzewidziana cyfra: {predicted_digit}")
        plt.imshow(img_array.squeeze(), cmap='gray')
        plt.title(f"Przewidziana: {predicted_digit}")
        plt.show()

    except FileNotFoundError:
        print("Błąd: Nie znaleziono pliku. Upewnij się, że ścieżka jest poprawna.")
    except Exception as e:
        print(f"Wystąpił nieoczekiwany błąd: {e}")


# --- Główna część skryptu ---

# Sprawdzenie, czy model już istnieje i jego wczytanie lub trening
if os.path.exists(MODEL_FILE):
    print("Wczytuję wytrenowany model...")
    model = keras.models.load_model(MODEL_FILE)
else:
    print("Brak zapisanego modelu. Rozpoczynam trening...")
    # 1. Ładowanie danych
    (x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()
    # 2. Normalizacja i zmiana kształtu
    x_train = x_train.astype("float32") / 255.0
    x_test = x_test.astype("float32") / 255.0
    x_train = np.expand_dims(x_train, -1)
    x_test = np.expand_dims(x_test, -1)

    # Definicja modelu
    num_classes = 10
    input_shape = (28, 28, 1)
    model = keras.Sequential([
        keras.Input(shape=input_shape),
        keras.layers.Conv2D(32, kernel_size=(3, 3), activation="relu"),
        keras.layers.MaxPooling2D(pool_size=(2, 2)),
        keras.layers.Conv2D(64, kernel_size=(3, 3), activation="relu"),
        keras.layers.MaxPooling2D(pool_size=(2, 2)),
        keras.layers.Flatten(),
        keras.layers.Dropout(0.5),
        keras.layers.Dense(100, activation="relu"),
        keras.layers.Dense(num_classes, activation="softmax"),
    ])

    # Kompilacja i trening
    model.compile(loss="sparse_categorical_crossentropy", optimizer="adam", metrics=["accuracy"])
    model.fit(x_train, y_train, batch_size=128, epochs=15, validation_split=0.1)
    print("Trening zakończony!")

    # Zapis modelu
    model.save(MODEL_FILE)
    print(f"Model zapisany w pliku: {MODEL_FILE}")

# Wyświetlenie podsumowania struktury modelu
model.summary()

# --- Interaktywne zgadywanie cyfr z obrazów użytkownika ---
while True:
    print("\n--- Zgadywanie cyfry z obrazu ---")
    user_input = input("Podaj ścieżkę do obrazu z cyfrą (lub wpisz 'wyjdz', aby zakończyć): ")

    if user_input.lower() in ['wyjdz', 'exit', 'q']:
        break

    predict_user_image(model, user_input)
