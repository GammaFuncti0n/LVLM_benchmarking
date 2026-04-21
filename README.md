# Quick start

```bash
docker build --build-arg UID=$(id -u) --build-arg GID=$(id -g) -t llmasajudge .
```

```bash
docker run --init -it -d --name llmasajudge_container --env-file .env --memory=32g --memory-swap=32g --shm-size=32g --cpuset-cpus=0-39 --gpus '"device=0,1,2,3,4,5,6"' -v $(pwd):/workspace llmasajudge
```

# Что в коде

## Generate

Генерация синтетических ответов модели. На маленькую модель `Qwen/Qwen3.5-2B` подается картинка, вопрос и генерируется ответ. Скрипт для запуска в 
```bash
python generate.py
```
Конфиг для параметров запуска находится в `configs/generate.yaml`

* table_file - это путь до таблицы с вопросами и картинками

* images_path - путь до изображений

* result_path - путь куда будет сохранен результат генерации.

Сам по себе скрипт утилитарный, только для генерации ответов на которых будет тестироваться метод detector.

## Detector

Скрипт для валидации ответов модели из generate. Для запуска:
```bash
python detector.py
```
Конфиг располагается в `configs/detector.yaml`. В нем параметры для модели и генерации.
