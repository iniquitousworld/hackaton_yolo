import os
import shutil
import random
import yaml

# --- НАСТРОЙКИ ---
SOURCE_DIR = 'all_data'      # все фото и txt
DATASET_DIR = 'dataset'      # готовый датасет

# СПИСОК КЛАССОВ 
CLASSES = [
    'person',       # 0
    'train',        # 1
    'helmet',       # 2
    'vest_blue',    # 3
    'vest_white',   # 4
    'vest_red',     # 5
    'bucket',       # 6
    'mop',          # 7
    'number_plate', # 8
    'side_train'    # 9
]

def create_structure():
    if os.path.exists(DATASET_DIR):
        shutil.rmtree(DATASET_DIR) # Удаляем старое, если было
    
    os.makedirs(f"{DATASET_DIR}/train/images")
    os.makedirs(f"{DATASET_DIR}/train/labels")
    os.makedirs(f"{DATASET_DIR}/val/images")
    os.makedirs(f"{DATASET_DIR}/val/labels")

def create_yaml():
    yaml_data = {
        'path': os.path.abspath(DATASET_DIR),
        'train': 'train/images',
        'val': 'val/images',
        'names': {i: name for i, name in enumerate(CLASSES)}
    }
    
    with open(f"{DATASET_DIR}/data.yaml", 'w') as f:
        yaml.dump(yaml_data, f, sort_keys=False)
    print(f"Создан файл конфигурации: {DATASET_DIR}/data.yaml")

def split_data():
    # Собираем все пары (картинка + текст)
    files = [f for f in os.listdir(SOURCE_DIR) if f.endswith('.png')]
    random.shuffle(files) # Перемешиваем
    
    split_idx = int(len(files) * 0.8) # 80% на обучение
    train_files = files[:split_idx]
    val_files = files[split_idx:]
    
    print(f"Всего изображений: {len(files)}")
    print(f"В обучение (Train): {len(train_files)}")
    print(f"В проверку (Val): {len(val_files)}")

    def copy_files(file_list, destination_tag):
        for filename in file_list:
            # Копируем картинку
            src_img = os.path.join(SOURCE_DIR, filename)
            dst_img = os.path.join(DATASET_DIR, destination_tag, 'images', filename)
            shutil.copy(src_img, dst_img)
            
            # Копируем txt (если есть)
            txt_name = os.path.splitext(filename)[0] + '.txt'
            src_txt = os.path.join(SOURCE_DIR, txt_name)
            if os.path.exists(src_txt):
                dst_txt = os.path.join(DATASET_DIR, destination_tag, 'labels', txt_name)
                shutil.copy(src_txt, dst_txt)

    copy_files(train_files, 'train')
    copy_files(val_files, 'val')
    print("Файлы разложены по папкам.")

if __name__ == "__main__":
    create_structure()
    split_data()
    create_yaml()
    print("ГОТОВО! Можно запускать обучение.")
