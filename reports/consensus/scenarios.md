# Сценарии Consensus Engine

Запуск: 2026-10-05 21:27 UTC. Сценариев: 72, совпало: 72, расхождений: 0.

Правила, на которых проверено (SHA-256):

- `src/hemoscan/twin_brain.py` `7a123198c75d7ed8`
- `src/hemoscan/inference_contracts.py` `20ae8e1e27a4f5dd`
- `configs/consensus_scenarios.json` `d47537337246dec4`

Ожидаемые статусы: Green — 10, NoResult — 1, Red — 20, Yellow — 38, отказ — 3

| ID | Сценарий | Ожидается | Движок | Итог |
|---|---|---|---|---|
| BASE-01 | Чистый мазок, оба стека согласны во всём | Green | Green | ok |
| BASE-02 | Большой чистый мазок | Green | Green | ok |
| BASE-03 | Только лейкоциты, все с общим подтипом | Green | Green | ok |
| LEUK-01 | Оба стека видят ALL-подобный лейкоцит | Red | Red | ok |
| LEUK-02 | ALL-подобный только у PyTorch: Keras не может его отменить | Red | Red | ok |
| LEUK-03 | ALL-подобный только у Keras | Red | Red | ok |
| LEUK-04 | Чуть выше порога у обоих (0,51) | Red | Red | ok |
| LEUK-05 | Чуть ниже порога у обоих (0,49) | Green | Green | ok |
| LEUK-06 | Пограничный разрыв 0,52 / 0,48: одна сторона Red | Red | Red | ok |
| LEUK-07 | Большая разница вероятностей без пересечения порога | Yellow | Yellow | ok |
| LEUK-08 | Разница ровно 0,35 считается существенной | Yellow | Yellow | ok |
| LEUK-09 | Разница 0,34 ещё не существенна | Green | Green | ok |
| LEUK-10 | Три ALL-подобных лейкоцита | Red | Red | ok |
| LEUK-11 | Keras упал, PyTorch видит ALL-подобный: Red сохраняется | Red | Red | ok |
| LEUK-12 | PyTorch недоступен, Keras видит ALL-подобный | Red | Red | ok |
| LEUK-13 | ALL-подобная клетка, которую нашёл только детектор Keras | Red | Red | ok |
| LEUK-14 | ALL-подобная клетка, которую пропустил детектор Keras | Red | Red | ok |
| LEUK-15 | ALL-подобный у PyTorch, у Keras нет ответа эксперта | Red | Red | ok |
| LEUK-16 | У PyTorch нет ответа эксперта, Keras видит ALL-подобный | Red | Red | ok |
| LEUK-17 | Оба нашли ALL-подобную клетку, но оба итоговых статуса Green (несогласованный отчёт) | Red | Red | ok |
| LEUK-18 | PyTorch нашёл ALL-подобную клетку, но сам написал Green | Red | Red | ok |
| RBC-01 | Серповидная клетка у обоих | Yellow | Yellow | ok |
| RBC-02 | Серповидная только у PyTorch | Yellow | Yellow | ok |
| RBC-03 | Овальная клетка у обоих | Yellow | Yellow | ok |
| RBC-04 | Овальная только у Keras | Yellow | Yellow | ok |
| RBC-05 | Большая разница по серповидности без пересечения порога | Yellow | Yellow | ok |
| RBC-06 | Низкие вероятности у обоих | Green | Green | ok |
| RBC-07 | Нет ответа эксперта Keras по серповидности | Yellow | Yellow | ok |
| RBC-08 | Оба нашли серповидную клетку, но оба статуса Green | Yellow | Yellow | ok |
| RBC-09 | Много серповидных клеток не делают кейс Red | Yellow | Yellow | ok |
| FORM-01 | Стеки разошлись в подтипе одного лейкоцита | Yellow | Yellow | ok |
| FORM-02 | Только 4 лейкоцита с общим подтипом | Yellow | Yellow | ok |
| FORM-03 | Порог формулы берётся из настроек | Green | Green | ok |
| FORM-04 | В мазке нет лейкоцитов | Yellow | Yellow | ok |
| FORM-05 | Оба стека отказались определять подтип | Yellow | Yellow | ok |
| FORM-06 | ALL-подобная клетка исключена, общих подтипов осталось 4 | Red | Red | ok |
| FORM-07 | Подтип вне списка формулы не засчитывается | Yellow | Yellow | ok |
| PLT-01 | Необычный тромбоцит у обоих | Yellow | Yellow | ok |
| PLT-02 | Необычный тромбоцит только у PyTorch | Yellow | Yellow | ok |
| PLT-03 | Необычный тромбоцит только у Keras | Yellow | Yellow | ok |
| PLT-04 | Оба отметили тромбоцит, но оба статуса Green | Yellow | Yellow | ok |
| ANEM-01 | Доля анемичных участков различается на 25 п.п. | Yellow | Yellow | ok |
| ANEM-02 | Различие ровно 20 п.п. существенно | Yellow | Yellow | ok |
| ANEM-03 | Различие 19 п.п. ещё допустимо | Green | Green | ok |
| ANEM-04 | Keras не вернул долю анемичных участков | Yellow | Yellow | ok |
| ANEM-05 | Стеки разошлись по одному участку | Yellow | Yellow | ok |
| ANEM-06 | Участки согласованы | Green | Green | ok |
| ANEM-07 | Участок есть только у PyTorch | Yellow | Yellow | ok |
| DET-01 | Клетку нашёл только детектор PyTorch | Yellow | Yellow | ok |
| DET-02 | Детектор Keras нашёл лишний объект | Yellow | Yellow | ok |
| DET-03 | Детекторы назвали одну клетку по-разному | Yellow | Yellow | ok |
| DET-04 | Все рамки сдвинуты: средний IoU ниже 0,85 | Yellow | Yellow | ok |
| DET-05 | Одна сдвинутая рамка среди точных не мешает | Green | Green | ok |
| DET-06 | Эксперты Keras работали не по рамкам PyTorch | Yellow | Yellow | ok |
| DET-07 | Обычный эритроцит, найденный только Keras | Yellow | Yellow | ok |
| DET-08 | Необычный тромбоцит, найденный только Keras | Yellow | Yellow | ok |
| DET-09 | ALL-подобная клетка, которую детектор Keras назвал эритроцитом | Red | Red | ok |
| BRAIN-01 | Keras упал, PyTorch Green: Green запрещён | Yellow | Yellow | ok |
| BRAIN-02 | PyTorch недоступен, Keras Green | Yellow | Yellow | ok |
| BRAIN-03 | Оба стека упали | NoResult | NoResult | ok |
| BRAIN-04 | Итоговые статусы Green и Yellow при одинаковых клетках | Yellow | Yellow | ok |
| BRAIN-05 | PyTorch написал Red без Red-клеток: статус всё равно Red | Red | Red | ok |
| BRAIN-06 | Оба написали Yellow при чистых клетках | Yellow | Yellow | ok |
| BRAIN-07 | Keras упал, PyTorch Yellow | Yellow | Yellow | ok |
| BRAIN-08 | Отчёты описывают разные снимки: движок отказывается | отказ | отказ | ok |
| BRAIN-09 | Keras завершён, но отчёта нет: движок отказывается | отказ | отказ | ok |
| BRAIN-10 | Неизвестный статус в отчёте: движок отказывается | отказ | отказ | ok |
| MIX-01 | Серповидные клетки и ALL-подобный лейкоцит | Red | Red | ok |
| MIX-02 | Три технических расхождения сразу | Yellow | Yellow | ok |
| MIX-03 | PyTorch упал, Keras Red по клетке, которой нет у PyTorch | Red | Red | ok |
| MIX-04 | ALL-подобный лейкоцит на фоне сдвинутых рамок и расхождения по анемии | Red | Red | ok |
| MIX-05 | Расхождение по одному лейкоциту не отменяет согласие по остальным | Yellow | Yellow | ok |
