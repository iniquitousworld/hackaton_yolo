from ultralytics import YOLO

if __name__ == '__main__':
    # Загружаем модель. 
    model = YOLO('yolov8s.pt') 

    # Запускаем обучение
    # data - путь к файлу, который создал предыдущий скрипт
    model.train(
        data='dataset/data.yaml', 
        epochs=150,     
        imgsz=960,        # Размер картинки
        batch=16,       
        device=0,        
        workers=2,
        name='train_v2',  # Название папки с результатами
        patience=25, 
        cache=True,       # Загрузка фото в ОЗУ для увеличения скорости обучения
        optimizer='AdamW',  
        rect=True,
        project='runs/detect'
    )
