CREATE TABLE knowledge_articles (
    id integer PRIMARY KEY,
    title text NOT NULL,
    body text NOT NULL
);
INSERT INTO knowledge_articles VALUES
(1, 'Обращения по уведомлениям',
'Для разбора доставки SMS запросите notification_id. Получите status, reason и attempts.
При unknown нельзя утверждать доставку или недоставку. Не повторяйте исходное сообщение автоматически.
Уведомление по обращению является отдельной операцией и требует подтверждения сотрудника.'),
(2, 'Подключение новых провайдеров',
'В демонстрационном каталоге отсутствуют сроки реализации новых интеграций.
Для оценки провайдера специалисту нужны документация API, способ авторизации и контракт статусов.
До оценки нельзя обещать поддержку провайдера и срок разработки.');
CREATE ROLE knowledge_reader LOGIN PASSWORD 'local-reader-password';
GRANT CONNECT ON DATABASE knowledge TO knowledge_reader;
GRANT USAGE ON SCHEMA public TO knowledge_reader;
GRANT SELECT ON knowledge_articles TO knowledge_reader;
ALTER ROLE knowledge_reader SET default_transaction_read_only = on;
