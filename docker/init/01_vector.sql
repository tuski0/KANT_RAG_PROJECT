-- PostgreSQL 컨테이너 최초 기동 시 자동 실행되는 초기화 스크립트
-- (docker-compose.yml에서 ./docker/init → /docker-entrypoint-initdb.d 로 마운트)
-- ※ 데이터 볼륨(pgdata)이 비어 있을 때 한 번만 실행됨. 다시 실행하려면 볼륨 삭제 필요 (docker compose down -v)

-- pgvector 확장 활성화: vector 타입과 코사인/L2 거리 연산자를 사용할 수 있게 함
CREATE EXTENSION IF NOT EXISTS vector;
