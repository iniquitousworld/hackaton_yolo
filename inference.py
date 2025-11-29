import cv2
import numpy as np
from ultralytics import YOLO
import easyocr
import sys
import os
import pandas as pd  # <--- Добавили для таблицы
from datetime import datetime
from collections import Counter, defaultdict, deque
from PIL import Image, ImageDraw, ImageFont

# --- НАСТРОЙКИ ---
VIDEO_PATH = 'video/repair.mov'
MODEL_PATH = 'best.pt'

# Путь сохранения формируем автоматически рядом с видео
dir_name = os.path.dirname(VIDEO_PATH)
base_name = os.path.basename(VIDEO_PATH).rsplit('.', 1)[0]
OUTPUT_PATH = os.path.join(dir_name, f"{base_name}_dashboard.mp4")
OUTPUT_REPORT_PATH = os.path.join(dir_name, f"{base_name}_report.csv") # <--- Путь для отчета

FONT_PATH = "arial.ttf" 

CONF_THRESHOLD = 0.3           
MIN_FRAMES_FOR_ID = 30         # количество кадров для выдачи уникального ID
OCR_WAIT_FRAMES = 120          # 120 кадров (полторы секунды) тишины

# Настройки дашборда
DASHBOARD_WIDTH = 500          # ширина боковой панели
GRAPH_HEIGHT = 150             # высота графика
BG_COLOR = (30, 30, 30)        # цвет фона панели

# Классы
CLASS_NAMES = {
    0: 'person', 1: 'train', 2: 'helmet', 3: 'vest_blue', 
    4: 'vest_white', 5: 'vest_red', 6: 'bucket', 7: 'mop', 
    8: 'number_plate', 9: 'side_train'
}

STATUS_RU = {
    "CLEANING": "УБОРКА", "REPAIR": "РЕМОНТ", "IDLE": "ПРОСТОЙ",
    "NO HELMET": "НЕТ КАСКИ!", "No Vest": "БЕЗ ЖИЛЕТА",
    "vest_blue": "СИНИЙ", "vest_white": "БЕЛЫЙ", "vest_red": "КРАСНЫЙ"
}

# Цвета для инфографики
COLORS = {
    "CLEANING": (255, 0, 255), "REPAIR": (0, 255, 0),
    "IDLE": (255, 255, 0), "UNSAFE": (255, 50, 50),
    "TEXT": (255, 255, 255), "TEXT_MUTED": (150, 150, 150),
    "GRAPH_LINE": (0, 200, 255)
}

print(">>> Загрузка...")
try:
    model = YOLO(MODEL_PATH)
except:
    sys.exit("Ошибка: модель не найдена!")

# Настройка OCR
reader = easyocr.Reader(['ru', 'en'], gpu=True)
ALLOWLIST = '0123456789АБВГДЕЁЖЗИЙКЛМНОПРСТУФХЦЧШЩЪЫЬЭЮЯABCEHKMOPT-' 

# --- ФУНКЦИИ ---

def preprocess_for_ocr(img):
    """
    Увеличивает резкость, делает черные буквы на белом фоне.
    """
    # 1. Делаем картинку в 2 раза больше, чтобы дырки в буквах не слипались
    img = cv2.resize(img, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)

    # 2. В ч/б
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    # 3. Бинаризация (Белый текст на черном фоне)
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    
    # 4. Фильтр мусора (удаляем мелкие точки)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    mask = np.zeros_like(binary)
    height, width = binary.shape
    
    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        # Если высота контура > 15% от высоты картинки
        if h > height * 0.15:
            cv2.drawContours(mask, [cnt], -1, 255, -1)
            
    # Применяем маску (оставляем только большие буквы)
    clean_image = cv2.bitwise_and(binary, binary, mask=mask)
    
    # 5. Делаем черные буквы на белом фоне.
    # EasyOCR лучше читает черное на белом.
    clean_image = cv2.bitwise_not(clean_image)
    
    return clean_image

def recognize_plate_extended(frame, box): 
    '''
    Распознавание номера поезда на расширенной области
    '''
    h_img, w_img, _ = frame.shape
    x1, y1, x2, y2 = map(int, box)
    w_box = x2 - x1
    
    # Расширение зоны 
    new_x1 = max(0, x1 - int(w_box * 0.05))
    new_x2 = min(w_img, x2 + int(w_box * 0.05)) 
    new_y1 = max(0, y1 - int((y2-y1) * 0.15))
    new_y2 = min(h_img, y2 + int((y2-y1) * 0.15))
    
    crop = frame[new_y1:new_y2, new_x1:new_x2]
    if crop.size == 0: return None
    
    processed_crop = preprocess_for_ocr(crop)
    
    try:
        results = reader.readtext(processed_crop, allowlist=ALLOWLIST, detail=0, paragraph=True)
        if results:
            text = " ".join(results)
            # если буква O стоит среди цифр, меняем на 0
            text = text.replace("O", "0") 

            # Фильтр: минимум 3 цифры в номере
            digits = sum(c.isdigit() for c in text)
            if digits < 3: return None
            
            return text
    except: pass
    return None

def get_iou(box1, box2):
    x1 = max(box1[0], box2[0]); y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2]); y2 = min(box1[3], box2[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    box1_area = (box1[2] - box1[0]) * (box1[3] - box1[1])
    return inter / box1_area if box1_area > 0 else 0

def is_nearby(p_box, o_box, m=0.5):
    w = p_box[2]-p_box[0]; h = p_box[3]-p_box[1]
    aura = [p_box[0]-w*m, p_box[1]-h*m, p_box[2]+w*m, p_box[3]+h*m]
    return (max(0, min(aura[2], o_box[2]) - max(aura[0], o_box[0])) * 
            max(0, min(aura[3], o_box[3]) - max(aura[1], o_box[1]))) > 0

def draw_bar(draw, x, y, w, h, val, max_val, color, label, font):
    """Рисует полосу загрузки (прогресс-бар)"""
    draw.rectangle([x, y + 25, x + w, y + 25 + h], fill=(50, 50, 50))
    if max_val > 0:
        fill_w = int(w * (val / max_val))
        draw.rectangle([x, y + 25, x + fill_w, y + 25 + h], fill=color)
    draw.text((x, y), f"{label}: {val}", font=font, fill=color)

def draw_graph(draw, x, y, w, h, history):
    """Рисует график активности"""
    draw.rectangle([x, y, x + w, y + h], fill=(20, 20, 20), outline=(60,60,60))
    if len(history) < 2: return
    max_y = max(history) if max(history) > 0 else 1
    points = []
    step = w / (len(history) - 1)
    for i, val in enumerate(history):
        px = x + i * step
        py = y + h - (val / max_y * (h - 10)) - 5
        points.append((px, py))
    draw.line(points, fill=COLORS["GRAPH_LINE"], width=2)

# --- ЗАПУСК ---
cap = cv2.VideoCapture(VIDEO_PATH)
width, height = int(cap.get(3)), int(cap.get(4))

# Размер итогового видео (оригинал + панель)
total_w = width + DASHBOARD_WIDTH
total_h = height

out = cv2.VideoWriter(OUTPUT_PATH, cv2.VideoWriter_fourcc(*'mp4v'), int(cap.get(5)), (total_w, total_h))

# Глобальные переменные
train_number = None       
scan_status = "ОЖИДАНИЕ" 
id_frame_counter = defaultdict(int)
valid_workers_history = set() 
current_workers_count = 0     
worker_count_history = deque(maxlen=50) # История для графика

# ПЕРЕМЕННЫЕ ДЛЯ ИТОГОВОГО ОТЧЕТА
start_time = datetime.now()     # Время начала работы
train_arrival_dt = None         # Точное время прибытия поезда
max_concurrent_workers = 0      # Макс. людей одновременно

# Логика поезда
prev_train_box = None
stability_timer = 0
ocr_hits = []

# Шрифты
try:
    font = ImageFont.truetype(FONT_PATH, 20)
    font_b = ImageFont.truetype(FONT_PATH, 24)
    font_title = ImageFont.truetype(FONT_PATH, 32)
except: 
    font = font_b = font_title = ImageFont.load_default()

print(">>> Запуск программы (Q - выход)")

while True:
    ret, frame = cap.read()
    if not ret: break

    # 1. Трекинг
    results = model.track(frame, persist=True, conf=CONF_THRESHOLD, verbose=False, tracker="bytetrack.yaml")[0]
    
    boxes = results.boxes.xyxy.cpu().numpy() if results.boxes else []
    cls = results.boxes.cls.int().cpu().tolist() if results.boxes else []
    ids = results.boxes.id.int().cpu().tolist() if results.boxes and results.boxes.id is not None else [-1]*len(boxes)

    persons, tools, trains, plates, helmets, vests = [], [], [], [], [], []
    current_workers_count = 0

    for box, c_id, t_id in zip(boxes, cls, ids):
        name = CLASS_NAMES.get(c_id)
        if not name: continue
        
        if name == 'person':
            current_workers_count += 1
            if t_id != -1:
                id_frame_counter[t_id] += 1
                if id_frame_counter[t_id] > MIN_FRAMES_FOR_ID:
                    valid_workers_history.add(t_id)
            persons.append({'id': t_id, 'box': box})

        elif name in ['bucket', 'mop']: tools.append(box)
        elif 'train' in name: trains.append(box)
        elif name == 'number_plate': plates.append(box)
        elif name == 'helmet': helmets.append(box)
        elif 'vest' in name: vests.append((box, name))

    # Собираем статистику для отчета
    if current_workers_count > max_concurrent_workers:
        max_concurrent_workers = current_workers_count

    worker_count_history.append(current_workers_count)

    # 3. Логика поезда
    if train_number is None and trains:
        main_train = max(trains, key=lambda b: (b[2]-b[0])*(b[3]-b[1])) # выбирает самый большой по площади поезд
        
        if prev_train_box is not None:
            delta = np.sum(np.abs(main_train - prev_train_box))
            size = ((main_train[2]-main_train[0]) + (main_train[3]-main_train[1])) / 2
            
            # Порог движения 1.2%
            rel_change = delta / size if size > 0 else 1.0

            if rel_change < 0.012: 
                stability_timer += 1
                pct = int(min(100, stability_timer/OCR_WAIT_FRAMES*100))
                scan_status = f"СТАБИЛИЗАЦИЯ {pct}%"
            else:
                stability_timer = 0
                scan_status = "ДВИЖЕНИЕ"
                ocr_hits = [] 
        
        prev_train_box = main_train

        if stability_timer > OCR_WAIT_FRAMES:
            scan_status = "ЧТЕНИЕ..."
            for plate in plates:
                if get_iou(plate, main_train) > 0.5:
                    # Если табличка очень далеко (< 2.5% ширины экрана) - не читаем
                    if (plate[2]-plate[0]) / width < 0.025:
                        scan_status = "ДАЛЕКО"; continue
                    
                    txt = recognize_plate_extended(frame, plate)
                    if txt: 
                        ocr_hits.append(txt)
            
            # Нужно 2 совпадения для уверенности
            if len(ocr_hits) >= 2:
                best, cnt = Counter(ocr_hits).most_common(1)[0]
                if cnt >= 2:
                    train_number = best
                    # Фиксируем время прибытия для отчета
                    train_arrival_dt = datetime.now()
                    scan_status = f"ПРИБЫЛ: {train_arrival_dt.strftime('%H:%M:%S')}"
                else:
                    ocr_hits = ocr_hits[-5:]

    # 4. Рисуем
    img_pil = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(img_pil)

    stats = {'repair': 0, 'clean': 0, 'idle': 0, 'unsafe': 0}

    for p in persons:
        box = p['box']
        has_helmet = any(get_iou(h, box) > 0.1 for h in helmets)
        vest = "No Vest"
        for v_b, v_n in vests:
            if get_iou(v_b, box) > 0.2: vest = v_n; break
        
        vest_ru = STATUS_RU.get(vest.replace('vest_', 'vest_'), "НЕТ")
        
        # Определяем статус
        is_cl = any(is_nearby(box, t, 0.6) for t in tools)
        is_rep = False if is_cl else any(is_nearby(box, tr, 0.3) for tr in trains)

        if is_cl: status = "CLEANING"; col = COLORS["CLEANING"]; stats['clean']+=1
        elif is_rep: status = "REPAIR"; col = COLORS["REPAIR"]; stats['repair']+=1
        else: status = "IDLE"; col = COLORS["IDLE"]; stats['idle']+=1
        
        if not has_helmet: status = "NO HELMET"; col = COLORS["UNSAFE"]; stats['unsafe']+=1

        x1,y1,x2,y2 = map(int, box)
        draw.rectangle([x1, y1, x2, y2], outline=col, width=3)
        
        draw.text((x1, y1-45), f"{vest_ru}", font=font, fill=(255,255,255))
        draw.text((x1, y1-20), STATUS_RU.get(status, status), font=font_b, fill=col)

    # 5. Дашборд
    # Создаем большой холст
    canvas = Image.new('RGB', (total_w, total_h), BG_COLOR)
    canvas.paste(img_pil, (0, 0)) # Видео слева
    draw_db = ImageDraw.Draw(canvas)
    
    # Координаты панели
    ox = width + 20 
    oy = 30

    # Заголовок
    draw_db.text((ox, oy), "AI АНАЛИТИКА", font=font_title, fill=(255, 255, 255))
    oy += 70

    # Блок поезда
    t_str = train_number if train_number else "---"
    t_col = COLORS["REPAIR"] if train_number else (100,100,100)
    draw_db.text((ox, oy), f"ПОЕЗД: {t_str}", font=font_b, fill=t_col)
    oy += 40
    draw_db.text((ox, oy), f"СТАТУС: {scan_status}", font=font, fill=(0, 200, 255))
    oy += 60

    # Блок статистики (Бары)
    bar_w = DASHBOARD_WIDTH - 60
    bar_h = 10
    total_p = current_workers_count if current_workers_count > 0 else 1
    
    draw_bar(draw_db, ox, oy, bar_w, bar_h, stats['repair'], total_p, COLORS["REPAIR"], "РЕМОНТ", font_b); oy += 60
    draw_bar(draw_db, ox, oy, bar_w, bar_h, stats['clean'], total_p, COLORS["CLEANING"], "УБОРКА", font_b); oy += 60
    draw_bar(draw_db, ox, oy, bar_w, bar_h, stats['idle'], total_p, COLORS["IDLE"], "ПРОСТОЙ", font_b); oy += 60
    draw_bar(draw_db, ox, oy, bar_w, bar_h, stats['unsafe'], total_p, COLORS["UNSAFE"], "НАРУШЕНИЯ", font_b); oy += 80

    # Блок общей инфо
    draw_db.text((ox, oy), f"ЛЮДЕЙ В КАДРЕ: {current_workers_count}", font=font_b, fill=COLORS["TEXT"])
    oy += 35
    draw_db.text((ox, oy), f"ВСЕГО УНИКАЛЬНЫХ: {len(valid_workers_history)}", font=font_b, fill=COLORS["TEXT_MUTED"])
    
    # График
    graph_y = total_h - GRAPH_HEIGHT - 20
    draw_db.text((ox, graph_y - 25), "АКТИВНОСТЬ (LIVE)", font=font, fill=COLORS["TEXT_MUTED"])
    draw_graph(draw_db, ox, graph_y, bar_w, GRAPH_HEIGHT, worker_count_history)

    # Сборка кадра
    final_frame = np.array(canvas)
    final_frame = cv2.cvtColor(final_frame, cv2.COLOR_RGB2BGR)

    out.write(final_frame)
    
    # Ресайз для показа
    view_scale = 0.6
    view_w, view_h = int(total_w * view_scale), int(total_h * view_scale)
    try: cv2.imshow("Result", cv2.resize(final_frame, (view_w, view_h)))
    except: pass

    if cv2.waitKey(1) == ord('q'): break

cap.release(); out.release(); cv2.destroyAllWindows()

# --- ФОРМИРОВАНИЕ ИТОГОВОГО ОТЧЕТА ---
end_time = datetime.now()
duration = end_time - start_time

# Подготовка данных для pandas
report_data = {
    'Параметр': [
        'Дата анализа',
        'Время начала',
        'Время окончания',
        'Общее время работы',
        'Номер поезда',
        'Время прибытия поезда',
        'Всего уникальных рабочих (ID)',
        'Макс. рабочих одновременно'
    ],
    'Значение': [
        start_time.strftime("%d-%m-%Y"),
        start_time.strftime("%H:%M:%S"),
        end_time.strftime("%H:%M:%S"),
        str(duration).split('.')[0], # Формат ЧЧ:ММ:СС
        train_number if train_number else "Не распознан",
        train_arrival_dt.strftime("%H:%M:%S") if train_arrival_dt else "-",
        len(valid_workers_history),
        max_concurrent_workers
    ]
}

df = pd.DataFrame(report_data)

# Вывод красивой таблички в консоль
print("\n" + "="*50)
print("ИТОГОВЫЙ ОТЧЕТ АНАЛИТИКИ")
print("="*50)
print(df.to_string(index=False))
print("="*50)

# Сохранение в CSV
try:
    df.to_csv(OUTPUT_REPORT_PATH, index=False, encoding='utf-8-sig', sep=';')
    print(f"Отчет сохранен в файл: {OUTPUT_REPORT_PATH}")
except Exception as e:
    print(f"Ошибка при сохранении отчета: {e}")

print(f"Видео сохранено в: {OUTPUT_PATH}")