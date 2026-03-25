import cv2
import numpy as np
import random
import time
import urllib.request
from pathlib import Path
from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.middleware.cors import CORSMiddleware
import uvicorn
from threading import Thread
from collections import deque, Counter

try:
    import mediapipe as mp
    from mediapipe.tasks.python import vision as mp_vision
    from mediapipe.tasks.python.vision import HandLandmarker, HandLandmarkerOptions
    from mediapipe.tasks.python.core import base_options as mp_base

    HAS_MEDIAPIPE = True
except ImportError:
    HAS_MEDIAPIPE = False

app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
# lock und min
GESTURE_LOCK = 2.5
MIN_CONFIDENCE = 0.55

MODELS_DIR = Path("models")
MODELS_DIR.mkdir(exist_ok=True)
HANDS_MODEL = MODELS_DIR / "hand_landmarker.task"

if HAS_MEDIAPIPE and not HANDS_MODEL.exists():
    print("Загружаем Hand Landmarker модель...")
    try:
        urllib.request.urlretrieve(
            "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task",
            HANDS_MODEL,
        )
        print("Модель загружена")
    except Exception as e:
        print(f"Ошибка загрузки: {e}")


def make_hands_detector():
    if not HAS_MEDIAPIPE or not HANDS_MODEL.exists():
        return None
    try:
        return HandLandmarker.create_from_options(
            HandLandmarkerOptions(
                base_options=mp_base.BaseOptions(model_asset_path=str(HANDS_MODEL)),
                running_mode=mp_vision.RunningMode.VIDEO,
                num_hands=2,
                min_hand_detection_confidence=0.55,
                min_hand_presence_confidence=0.50,
                min_tracking_confidence=0.55,
            )
        )
    except Exception as e:
        print(f"Ошибка создания детектора: {e}")
        return None


def count_fingers(landmarks, hand_side):
    try:
        if hand_side == "Right":
            thumb_up = landmarks[4].x < landmarks[3].x - 0.01
        else:
            thumb_up = landmarks[4].x > landmarks[3].x + 0.01
        index_up = landmarks[8].y < landmarks[5].y - 0.08
        middle_up = landmarks[12].y < landmarks[9].y - 0.08
        ring_up = landmarks[16].y < landmarks[13].y - 0.08
        pinky_up = landmarks[20].y < landmarks[17].y - 0.08
        if middle_up and ring_up and pinky_up and not index_up and not thumb_up:
            return 3
        return sum([thumb_up, index_up, middle_up, ring_up, pinky_up])
    except Exception:
        return 0


def fallback_count_fingers(frame):
    try:
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        m1 = cv2.inRange(
            hsv, np.array([0, 15, 40], np.uint8), np.array([25, 200, 255], np.uint8)
        )
        m2 = cv2.inRange(
            hsv, np.array([160, 15, 40], np.uint8), np.array([180, 200, 255], np.uint8)
        )
        mask = cv2.bitwise_or(m1, m2)
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
        mask = cv2.dilate(mask, k, iterations=2)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k, iterations=2)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k, iterations=1)
        contours, _ = cv2.findContours(
            mask, cv2.RETR_RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        if not contours:
            return 0
        cnt = max(contours, key=cv2.contourArea)
        if cv2.contourArea(cnt) < 3000:
            return 0
        hi = cv2.convexHull(cnt, returnPoints=False)
        if hi is None or len(hi) < 3:
            return 0
        try:
            defects = cv2.convexityDefects(cnt, hi)
        except:
            return 0
        if defects is None:
            return 1
        fc = 1
        for i in range(defects.shape[0]):
            s, e, f, d = defects[i, 0]
            st = tuple(cnt[s][0])
            en = tuple(cnt[e][0])
            fa = tuple(cnt[f][0])
            if d / 256 < 15:
                continue
            a = np.sqrt((en[0] - st[0]) ** 2 + (en[1] - st[1]) ** 2)
            b = np.sqrt((fa[0] - st[0]) ** 2 + (fa[1] - st[1]) ** 2)
            c = np.sqrt((en[0] - fa[0]) ** 2 + (en[1] - fa[1]) ** 2)
            if b * c == 0:
                continue
            if (
                np.arccos(np.clip((b**2 + c**2 - a**2) / (2 * b * c), -1, 1))
                <= np.pi / 2
            ):
                fc += 1
        return min(fc, 5)
    except:
        return 0


class GestureStabilizer:
    CONFIRM_SLOW = 10
    CONFIRM_FAST = 3

    def __init__(self, lock_time=2.5):
        self.lock_time = lock_time
        self.locked_until = 0.0
        self.last_gesture = -1
        self.stable_value = 0
        self.candidate_value = 0
        self.candidate_count = 0

    def _needed(self, v):
        return self.CONFIRM_FAST if v in (4, 5) else self.CONFIRM_SLOW

    def add_finger_count(self, f):
        if f == self.candidate_value:
            self.candidate_count += 1
        else:
            self.candidate_value = f
            self.candidate_count = 1
        if self.candidate_count >= self._needed(self.candidate_value):
            self.stable_value = self.candidate_value

    def get_finger_count(self):
        return self.stable_value

    def get_stable_gesture(self):
        now = time.time()
        if now > self.locked_until:
            self.locked_until = 0
            self.last_gesture = -1
        v = self.stable_value
        if v <= 0 or v == self.last_gesture or self.locked_until > 0:
            return -1
        self.last_gesture = v
        self.locked_until = now + self.lock_time
        return v

    def is_locked(self):
        return time.time() < self.locked_until


# ════════════════════════════════════════════════════════════════════════════
# ══ НОВЫЕ ФУНКЦИИ ГЕНЕРАЦИИ ЗАДАЧ ══════════════════════════════════════════
# ════════════════════════════════════════════════════════════════════════════


# ──── SCHWER A: Сложные цепочки + и - ────────────────────────────────────
def gen_task_a():
    """Генерирует сложные задачи с + и -, от 3 до 6 членов в разброс"""
    num_operations = random.randint(3, 6)  # 3-6 чисел
    operations = [random.choice(["+", "-"]) for _ in range(num_operations - 1)]

    # Генерируем числа подходящего размера
    numbers = [random.randint(10, 99) for _ in range(num_operations)]

    # Строим выражение
    expr = str(numbers[0])
    for i, op in enumerate(operations):
        expr += f" {op} {numbers[i + 1]}"

    # Вычисляем ответ
    answer = eval(expr)

    # Перепроверяем, что ответ разумный (положительный)
    if answer < 0:
        answer = abs(answer)
        # Перестраиваем с гарантией положительного результата
        expr = str(numbers[0])
        current = numbers[0]
        for i in range(1, num_operations):
            if current - numbers[i] >= 0:
                expr += f" - {numbers[i]}"
                current -= numbers[i]
            else:
                expr += f" + {numbers[i]}"
                current += numbers[i]
        answer = current

    return {"question": expr + " = ?", "answer": answer, "type": "math"}


# ──── SCHWER B: Смешанные операции + - × ÷ ────────────────────────────────
def gen_task_b():
    """Генерирует сложные задачи с +, -, ×, ÷ в разброс (обязательно × или ÷)"""
    num_operations = random.randint(2, 4)

    # Гарантируем что будут × или ÷
    operations = []
    has_mult_div = False

    for i in range(num_operations):
        if not has_mult_div and random.random() < 0.6:  # 60% шанс добавить × или ÷
            op = random.choice(["×", "÷"])
            operations.append(op)
            has_mult_div = True
        else:
            operations.append(random.choice(["+", "-", "×", "÷"]))

    # Если всё же нет × или ÷, добавляем одну
    if not has_mult_div:
        idx = random.randint(0, len(operations) - 1)
        operations[idx] = random.choice(["×", "÷"])

    numbers = []
    for i, op in enumerate(operations):
        if op in ["+", "-"]:
            numbers.append(random.randint(5, 50))
        elif op == "×":
            numbers.append(random.randint(2, 10))
        else:  # ÷
            numbers.append(random.randint(2, 8))

    # Добавляем первое число
    numbers.insert(0, random.randint(10, 100))

    # Строим выражение для расчета (слева направо)
    expr = str(numbers[0])
    for i, op in enumerate(operations):
        expr += f" {op} {numbers[i + 1]}"

    # Вычисляем ответ (имитируя слева направо)
    result = numbers[0]
    for i, op in enumerate(operations):
        if op == "+":
            result += numbers[i + 1]
        elif op == "-":
            result -= numbers[i + 1]
        elif op == "×":
            result *= numbers[i + 1]
        elif op == "÷":
            result = int(result / numbers[i + 1])

    answer = int(result)

    return {"question": expr + " = ?", "answer": answer, "type": "math"}


# ──── SCHWER C: Числовые последовательности и текстовые задачи ────────────
def gen_sequence():
    """Генерирует 5 вариантов числовых последовательностей"""
    seq_type = random.randint(1, 5)

    if seq_type == 1:  # Арифметическая прогрессия
        start = random.randint(1, 20)
        diff = random.randint(1, 10)
        question = f"{start}, {start + diff}, {start + 2 * diff}, {start + 3 * diff}, ?"
        answer = start + 4 * diff

    elif seq_type == 2:  # Геометрическая прогрессия
        start = random.randint(1, 5)
        ratio = random.randint(2, 4)
        question = (
            f"{start}, {start * ratio}, {start * ratio**2}, {start * ratio**3}, ?"
        )
        answer = start * (ratio**4)

    elif seq_type == 3:  # Убывающая арифметическая
        start = random.randint(40, 100)
        diff = random.randint(2, 10)
        question = f"{start}, {start - diff}, {start - 2 * diff}, {start - 3 * diff}, ?"
        answer = start - 4 * diff

    elif seq_type == 4:  # Фибоначчи-подобная
        a = random.randint(1, 8)
        b = random.randint(1, 8)
        c = a + b
        d = b + c
        e = c + d
        question = f"{a}, {b}, {c}, {d}, ?"
        answer = e

    else:  # seq_type == 5 - Комбинированная
        start = random.randint(1, 10)
        diff = random.randint(1, 5)
        q1, q2, q3, q4 = start, start + diff, start + 3 * diff, start + 6 * diff
        question = f"{q1}, {q2}, {q3}, {q4}, ?"
        answer = start + 10 * diff

    return question, int(answer)


def gen_word_problem():
    """Генерирует 10+ вариантов текстовых задач в разброс"""
    task_type = random.randint(1, 12)

    if task_type == 1:  # Яблоки
        a = random.randint(15, 50)
        b = random.randint(5, 15)
        c = random.randint(5, 15)
        question = (
            f"У Анны было {a} яблок. Она дала {b} и получила {c}. Сколько теперь?"
        )
        answer = a - b + c

    elif task_type == 2:  # Книга и деньги
        price = random.randint(20, 60)
        money = random.randint(10, price - 5)
        question = f"Книга стоит {price} €. У Макса {money} €. Сколько не хватает?"
        answer = price - money

    elif task_type == 3:  # Поезд и км
        speed = random.randint(50, 120)
        hours = random.randint(2, 6)
        question = f"Поезд едет {speed} км/ч. Как далеко за {hours} часов?"
        answer = speed * hours

    elif task_type == 4:  # Конфеты
        candies = random.randint(3, 9) * random.randint(3, 9)
        kids = random.randint(3, 9)
        question = f"Есть {candies} конфет для {kids} детей поровну. Каждому?"
        answer = candies // kids

    elif task_type == 5:  # Ученики в классах
        a = random.randint(20, 35)
        b = random.randint(20, 35)
        question = f"В классе A {a} учеников, в классе B {b}. Всего?"
        answer = a + b

    elif task_type == 6:  # Деньги и покупки
        price1 = random.randint(10, 30)
        price2 = random.randint(10, 30)
        money = random.randint(50, 100)
        question = f"Ручка {price1} €, блокнот {price2} €. Из {money} €, остаток?"
        answer = money - price1 - price2

    elif task_type == 7:  # Возраст
        age1 = random.randint(10, 30)
        age2 = random.randint(5, 15)
        question = f"Марку {age1} лет, его сестре {age2}. На сколько старше?"
        answer = age1 - age2

    elif task_type == 8:  # Расходы по дням
        daily = random.randint(5, 20)
        days = random.randint(5, 10)
        question = f"Каждый день тратит {daily} €. За {days} дней сколько?"
        answer = daily * days

    elif task_type == 9:  # Рост коллекции
        start = random.randint(10, 30)
        add1 = random.randint(5, 15)
        add2 = random.randint(5, 15)
        question = f"Было {start} марок, добавил {add1}, потом {add2}. Всего?"
        answer = start + add1 + add2

    elif task_type == 10:  # Разделение товара
        total = random.randint(20, 60)
        give = random.randint(5, 20)
        question = f"Было {total} €. Потратил {give}. Осталось?"
        answer = total - give

    elif task_type == 11:  # Скорость и время
        distance = random.randint(100, 300)
        speed = random.randint(20, 80)
        question = f"{distance} км на скорости {speed} км/ч. Часов в пути?"
        answer = distance // speed

    else:  # task_type == 12 - Площадь
        length = random.randint(5, 15)
        width = random.randint(5, 15)
        question = f"Прямоугольник {length}м × {width}м. Площадь?"
        answer = length * width

    return question, int(answer)


def gen_task_c():
    """SCHWER C: Смешанные логические задачи (последовательности и текстовые)"""
    if random.random() < 0.5:
        question, answer = gen_sequence()
        return {"question": question, "answer": answer, "type": "sequence"}
    else:
        question, answer = gen_word_problem()
        return {"question": question, "answer": answer, "type": "word"}


# ════════════════════════════════════════════════════════════════════════════
# ══ КОНФИГИ И ОСТАЛЬНОЙ КОД ════════════════════════════════════════════════
# ════════════════════════════════════════════════════════════════════════════

FLASH_CONFIG = {
    1: dict(count=5, min_n=1, max_n=9, speed=2.0, label="Leicht"),
    2: dict(count=8, min_n=1, max_n=15, speed=1.3, label="Mittel"),
}

SCHWER_COUNTS = {"A": 5, "B": 5, "C": 5}


class GameState:
    def __init__(self):
        self.fingers_detected = 0
        self.camera_status = "initializing"
        self.game_active = False
        self.numbers = []
        self.game_sum = 0
        self.current_level = 0
        self.current_mode = "flash"
        self.schwer_sub = ""
        self.schwer_tasks = []
        self.schwer_index = 0
        self.gesture_stabilizer = GestureStabilizer(lock_time=GESTURE_LOCK)

    def reset(self):
        self.game_active = False
        self.numbers = []
        self.game_sum = 0
        self.current_level = 0
        self.current_mode = "flash"
        self.schwer_sub = ""
        self.schwer_tasks = []
        self.schwer_index = 0


game_state = GameState()


def finger_detection():
    global game_state
    hands_detector = make_hands_detector() if HAS_MEDIAPIPE else None
    try:
        cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
        if not cap.isOpened():
            cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            print("Камера не открывается!")
            game_state.camera_status = "error"
            return

        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        cap.set(cv2.CAP_PROP_FPS, 30)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        print("Камера запущена")
        game_state.camera_status = "ready"

        frame_count = 0
        last_log = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                continue
            try:
                frame = cv2.flip(frame, 1)
                frame_count += 1
                cur = 0
                if HAS_MEDIAPIPE and hands_detector:
                    try:
                        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                        img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                        hr = hands_detector.detect_for_video(
                            img, int(frame_count / 30 * 1000)
                        )
                        if hr.hand_landmarks:
                            bf = 0
                            bc = 0.0
                            for i, lm in enumerate(hr.hand_landmarks):
                                hs = "Right"
                                hc = 0.8
                                if hr.handedness and len(hr.handedness) > i:
                                    hs = hr.handedness[i][0].category_name
                                    hc = hr.handedness[i][0].score
                                if hc < MIN_CONFIDENCE:
                                    continue
                                f = count_fingers(lm, hs)
                                if hc > bc:
                                    bf = f
                                    bc = hc
                            cur = bf
                    except:
                        cur = fallback_count_fingers(frame)
                else:
                    cur = fallback_count_fingers(frame)

                game_state.gesture_stabilizer.add_finger_count(cur)
                game_state.fingers_detected = (
                    game_state.gesture_stabilizer.get_finger_count()
                )

                now = time.time()
                if now - last_log > 1.0:
                    last_log = now
                    st = game_state.gesture_stabilizer
                    print(
                        f"Stabil: {game_state.fingers_detected} | raw: {cur} | "
                        f"Kandidat: {st.candidate_value}×{st.candidate_count}/{st._needed(st.candidate_value)}"
                    )
                time.sleep(0.033)
            except:
                continue
    except Exception as e:
        print(f"Ошибка: {e}")
        game_state.camera_status = "error"


# ════════════════════════════════════════════════════════════════════════════
# ══ API ENDPOINTS ═══════════════════════════════════════════════════════════
# ════════════════════════════════════════════════════════════════════════════


@app.get("/")
async def index():
    return FileResponse("index.html")


@app.get("/api/status")
async def get_status():
    return {
        "fingers": game_state.fingers_detected,
        "camera": game_state.camera_status,
        "game_sum": game_state.game_sum,
        "game_active": game_state.game_active,
        "locked": game_state.gesture_stabilizer.is_locked(),
    }


@app.get("/api/fingers")
async def get_fingers():
    return {"fingers": game_state.fingers_detected}


@app.get("/api/gesture")
async def get_gesture():
    g = game_state.gesture_stabilizer.get_stable_gesture()
    if g > 0:
        print(f"Geste: {g}")
    return {"gesture": g}


@app.get("/api/start/{level}")
async def start_flash(level: int):
    if level not in FLASH_CONFIG:
        return {"error": "Invalid level"}
    cfg = FLASH_CONFIG[level]
    numbers = [random.randint(cfg["min_n"], cfg["max_n"]) for _ in range(cfg["count"])]
    game_state.numbers = numbers
    game_state.game_sum = sum(numbers)
    game_state.game_active = True
    game_state.current_level = level
    game_state.current_mode = "flash"
    print(f"Flash {cfg['label']} | {numbers} | Сумма: {game_state.game_sum}")
    return {
        "level": level,
        "numbers": numbers,
        "speed": cfg["speed"],
        "count": cfg["count"],
        "label": cfg["label"],
    }


@app.get("/api/check/{answer}")
async def check_flash(answer: int):
    correct = answer == game_state.game_sum
    game_state.game_active = False
    return {"correct": correct, "answer": game_state.game_sum}


@app.get("/api/schwer/start/{sub}")
async def start_schwer(sub: str):
    sub = sub.upper()
    if sub not in ("A", "B", "C"):
        return {"error": "Invalid sub"}
    gen = {"A": gen_task_a, "B": gen_task_b, "C": gen_task_c}[sub]
    count = SCHWER_COUNTS[sub]
    tasks = [gen() for _ in range(count)]
    game_state.schwer_tasks = tasks
    game_state.schwer_index = 0
    game_state.schwer_sub = sub
    game_state.game_active = True
    game_state.current_mode = "schwer"
    print(f"Schwer {sub} | {count} задач")
    return {"sub": sub, "count": count, "task": tasks[0], "index": 0}


@app.get("/api/schwer/check/{answer}")
async def schwer_check(answer: int):
    i = game_state.schwer_index
    if i >= len(game_state.schwer_tasks):
        return {
            "correct": False,
            "answer": 0,
            "index": i,
            "total": len(game_state.schwer_tasks),
        }
    task = game_state.schwer_tasks[i]
    correct = int(answer) == int(task["answer"])
    print(
        f"Задача {i}: '{task['question']}' | правильно={task['answer']} | введено={answer} | верно={correct}"
    )
    return {
        "correct": correct,
        "answer": task["answer"],
        "index": i,
        "total": len(game_state.schwer_tasks),
    }


@app.get("/api/schwer/next")
async def schwer_next():
    i = game_state.schwer_index + 1
    if i >= len(game_state.schwer_tasks):
        game_state.game_active = False
        return {"done": True}
    game_state.schwer_index = i
    return {
        "done": False,
        "task": game_state.schwer_tasks[i],
        "index": i,
        "total": len(game_state.schwer_tasks),
    }


@app.get("/api/restart")
async def restart_game():
    if game_state.current_mode == "schwer" and game_state.schwer_sub:
        sub = game_state.schwer_sub
        gen = {"A": gen_task_a, "B": gen_task_b, "C": gen_task_c}[sub]
        count = SCHWER_COUNTS[sub]
        tasks = [gen() for _ in range(count)]
        game_state.schwer_tasks = tasks
        game_state.schwer_index = 0
        game_state.game_active = True
        return {
            "sub": sub,
            "count": count,
            "task": tasks[0],
            "index": 0,
            "mode": "schwer",
        }
    if game_state.current_level in FLASH_CONFIG:
        level = game_state.current_level
        cfg = FLASH_CONFIG[level]
        numbers = [
            random.randint(cfg["min_n"], cfg["max_n"]) for _ in range(cfg["count"])
        ]
        game_state.numbers = numbers
        game_state.game_sum = sum(numbers)
        game_state.game_active = True
        return {
            "level": level,
            "numbers": numbers,
            "speed": cfg["speed"],
            "count": cfg["count"],
            "label": cfg["label"],
            "mode": "flash",
        }
    return {"error": "No active game"}


@app.get("/api/exit")
async def exit_game():
    game_state.reset()
    print("Menu")
    return {"ok": True}


if __name__ == "__main__":
    Thread(target=finger_detection, daemon=True).start()
    print("=" * 70)
    print("MathMind Flash Anzan - v3.5")
    print("=" * 70)
    print("http://127.0.0.1:5000")
    print("1 Leicht (Flash)")
    print("2 Mittel (Flash)")
    print("3 Schwer Untermenü (A/B/C)")
    print("4 Neustart")
    print("5 Beenden")
    print("=" * 70)
    uvicorn.run(app, host="127.0.0.1", port=5000, log_level="error")
