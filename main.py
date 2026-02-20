from selenium import webdriver
from selenium.webdriver.chrome.service import Service as ChromeService
import time
from datetime import datetime, timedelta
from imageai.Detection import ObjectDetection
import os
from google.cloud import firestore, storage


# =========================
# 1) Конфігурація через змінні середовища
# =========================


GOOGLE_CREDENTIALS = os.getenv("GOOGLE_APPLICATION_CREDENTIALS")
CAMERA_SOURCE_URL = os.getenv("CAMERA_SOURCE_URL")

FIREBASE_BUCKET = os.getenv("FIREBASE_BUCKET")
FIRESTORE_COLLECTION = os.getenv("FIRESTORE_COLLECTION", "cameras")
FIRESTORE_DOCUMENT_ID = os.getenv("FIRESTORE_DOCUMENT_ID", "1")

CHROMEDRIVER_PATH = os.getenv("CHROMEDRIVER_PATH")
MODEL_PATH = os.getenv("MODEL_PATH")

CAPTURE_INTERVAL_SECONDS = int(os.getenv("CAPTURE_INTERVAL_SECONDS", "15"))
PAGE_LOAD_WAIT_SECONDS = int(os.getenv("PAGE_LOAD_WAIT_SECONDS", "5"))
HEADLESS = os.getenv("HEADLESS", "false").lower() == "true"


# =========================
# 2) Валідація конфігурації
# =========================
def require_env(name: str, value: str):
    """Перевіряє, що змінна середовища задана. Якщо ні — кидає помилку з підказкою."""
    if not value:
        raise RuntimeError(f"Не задано {name}. Додай його у .env або в змінні середовища.")


require_env("GOOGLE_APPLICATION_CREDENTIALS", GOOGLE_CREDENTIALS)
require_env("CAMERA_SOURCE_URL", CAMERA_SOURCE_URL)
require_env("FIREBASE_BUCKET", FIREBASE_BUCKET)
require_env("CHROMEDRIVER_PATH", CHROMEDRIVER_PATH)
require_env("MODEL_PATH", MODEL_PATH)

# Встановлюємо шлях до ключа сервісного акаунту Google Cloud / Firebase
os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = GOOGLE_CREDENTIALS


# =========================
# 3) Ініціалізація клієнтів Firebase
# =========================
storage_client = storage.Client()
db = firestore.Client()

# Базова папка виконання скрипта
exec_path = os.getcwd()


# =========================
# 4) Налаштування Selenium (Chrome)
# =========================
chrome_options = webdriver.ChromeOptions()

# Ігноруємо SSL помилки
chrome_options.add_argument("--ignore-certificate-errors")

# Вимикаємо діалоги повторної відправки форм
chrome_options.add_argument("--disable-prompt-on-repost")

# За потреби запускаємо без вікна браузера
if HEADLESS:
    chrome_options.add_argument("--headless=new")

chrome_service = ChromeService(CHROMEDRIVER_PATH)
driver = webdriver.Chrome(service=chrome_service, options=chrome_options)


# =========================
# 5) Ініціалізація моделі детекції
# =========================
detector = ObjectDetection()
detector.setModelTypeAsRetinaNet()
detector.setModelPath(os.path.join(exec_path, MODEL_PATH))
detector.loadModel()

# Детектимо тільки людей
custom_objects = detector.CustomObjects(person=True)


def upload_image_to_storage(local_file_path: str, destination_name: str) -> str:
    """
    Завантажує файл у Firebase Storage та повертає підписаний URL.

    local_file_path: шлях до файла на диску
    destination_name: ім'я файла в бакеті (робимо унікальним, щоб не перезаписувати)
    """
    bucket = storage_client.bucket(FIREBASE_BUCKET)
    blob = bucket.blob(destination_name)
    blob.upload_from_filename(local_file_path)

    # Генеруємо signed URL
    expiration = datetime.now() + timedelta(days=365)
    return blob.generate_signed_url(expiration)


def append_photo_record(collection_name: str, document_id: str, image_url: str, people_count: int):
    """
    Додає запис у масив photos в документі Firestore.
    Кожен запис містить: id, url, count, createdAt.
    """
    doc_ref = db.collection(collection_name).document(document_id)

    image_data = {
        "id": datetime.now().strftime("%Y%m%d%H%M%S%f"),
        "url": image_url,
        "count": people_count,
        "createdAt": datetime.now(),
    }

    doc = doc_ref.get()
    existing = doc.to_dict() or {}
    photos = existing.get("photos", [])
    photos.append(image_data)

    doc_ref.update({"photos": photos})


try:
    # =========================
    # 6) Відкриваємо джерело зображення
    # =========================
    driver.get(CAMERA_SOURCE_URL)
    time.sleep(PAGE_LOAD_WAIT_SECONDS)

    counter = 1

    while True:
        # =========================
        # 7) Знімаємо скріншот сторінки
        # =========================
        current_time = datetime.now().strftime("%Y%m%d_%H%M%S")
        screenshot_name = f"screenshot_{current_time}_{counter}.png"
        screenshot_path = os.path.join(exec_path, screenshot_name)

        driver.save_screenshot(screenshot_path)
        print(f"Зроблено скріншот №{counter}: {screenshot_name}")

        # =========================
        # 8) Детекція людей на зображенні
        # =========================
        output_name = f"output_ai_{current_time}_{counter}.jpg"
        output_path = os.path.join(exec_path, output_name)

        detections = detector.detectObjectsFromImage(
            custom_objects=custom_objects,
            display_object_name=False,
            display_percentage_probability=False,
            input_image=screenshot_path,
            output_image_path=output_path,
        )

        people_count = len(detections)

        # =========================
        # 9) Завантаження в Storage
        # =========================
        storage_object_name = f"camera_frames/{output_name}"
        image_url = upload_image_to_storage(output_path, storage_object_name)
        print(f"URL зображення: {image_url}")

        # =========================
        # 10) Запис у Firestore (url + кількість людей + час)
        # =========================
        append_photo_record(FIRESTORE_COLLECTION, FIRESTORE_DOCUMENT_ID, image_url, people_count)
        print(f"Записано в Firestore: count={people_count}")

        counter += 1
        time.sleep(CAPTURE_INTERVAL_SECONDS)

finally:
    # =========================
    # 11) Завершення роботи
    # =========================
    driver.quit()