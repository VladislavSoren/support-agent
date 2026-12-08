# Чтение уведомления

`GET /v1/notifications/{notification_id}` возвращает `status`, `reason` и `attempts`. Идентификатор берут из поля `notification_id` ответа на отправку. HTTP 404 означает, что запись не найдена. Для проверки состояния используют API Dispatcher.
