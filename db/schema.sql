-- BankShield AI v0.1 — fresh local database initialization only.
-- Run as the database owner. All telemetry must be synthetic in V1.
BEGIN;

SET TIME ZONE 'UTC';

-- Local development credentials only. Do not expose this database publicly.
CREATE ROLE bankshield_reader LOGIN PASSWORD 'bankshield_reader_dev'
    NOSUPERUSER NOCREATEDB NOCREATEROLE NOINHERIT NOREPLICATION NOBYPASSRLS;

CREATE SCHEMA bankshield_internal;
CREATE SCHEMA benchmark;
REVOKE ALL ON SCHEMA bankshield_internal, benchmark FROM PUBLIC;
REVOKE CREATE ON SCHEMA public FROM PUBLIC;

-- Shared UUID registry enforces global event ID uniqueness across tables.
CREATE TABLE bankshield_internal.event_ids (
    event_id UUID PRIMARY KEY
);

CREATE FUNCTION bankshield_internal.register_event_id()
RETURNS TRIGGER LANGUAGE plpgsql AS $$
BEGIN
    INSERT INTO bankshield_internal.event_ids(event_id) VALUES (NEW.event_id);
    RETURN NEW;
END;
$$;

-- Updating or deleting events is forbidden; new facts are appended.
CREATE FUNCTION bankshield_internal.reject_event_mutation()
RETURNS TRIGGER LANGUAGE plpgsql AS $$
BEGIN
    RAISE EXCEPTION 'Immutable event table: % is not permitted on %', TG_OP, TG_TABLE_NAME
        USING ERRCODE = '55000';
END;
$$;

CREATE TABLE public.auth_events (
    event_id UUID PRIMARY KEY,
    account_id UUID NOT NULL,
    session_id UUID,
    event_time TIMESTAMPTZ NOT NULL,
    ingested_at TIMESTAMPTZ NOT NULL,
    source VARCHAR(64) NOT NULL CHECK (btrim(source) <> ''),
    schema_version SMALLINT NOT NULL DEFAULT 1 CHECK (schema_version = 1),
    metadata JSONB NOT NULL DEFAULT '{}'::jsonb CHECK (jsonb_typeof(metadata) = 'object'),
    CHECK (isfinite(event_time) AND isfinite(ingested_at)),
    event_type VARCHAR(40) NOT NULL CHECK (event_type IN ('login', 'mfa_challenge', 'password_reset')),
    outcome VARCHAR(20) NOT NULL CHECK (outcome IN ('success', 'failure', 'pending')),
    device_id UUID,
    ip_address INET CHECK (masklen(ip_address) = CASE family(ip_address) WHEN 4 THEN 32 ELSE 128 END),
    country_code CHAR(2) CHECK (country_code ~ '^[A-Z]{2}$'),
    auth_method VARCHAR(20) NOT NULL CHECK (auth_method IN ('password', 'otp', 'passkey', 'recovery')),
    failure_reason VARCHAR(64)
);

CREATE INDEX auth_events_account_time_idx ON public.auth_events (account_id, event_time, event_id);
CREATE INDEX auth_events_session_idx ON public.auth_events (session_id);
CREATE TRIGGER register_event_id AFTER INSERT ON public.auth_events
    FOR EACH ROW EXECUTE FUNCTION bankshield_internal.register_event_id();
CREATE TRIGGER reject_event_mutation BEFORE UPDATE OR DELETE ON public.auth_events
    FOR EACH ROW EXECUTE FUNCTION bankshield_internal.reject_event_mutation();
CREATE TRIGGER reject_event_truncate BEFORE TRUNCATE ON public.auth_events
    FOR EACH STATEMENT EXECUTE FUNCTION bankshield_internal.reject_event_mutation();

CREATE TABLE public.device_events (
    event_id UUID PRIMARY KEY,
    account_id UUID NOT NULL,
    session_id UUID,
    event_time TIMESTAMPTZ NOT NULL,
    ingested_at TIMESTAMPTZ NOT NULL,
    source VARCHAR(64) NOT NULL CHECK (btrim(source) <> ''),
    schema_version SMALLINT NOT NULL DEFAULT 1 CHECK (schema_version = 1),
    metadata JSONB NOT NULL DEFAULT '{}'::jsonb CHECK (jsonb_typeof(metadata) = 'object'),
    CHECK (isfinite(event_time) AND isfinite(ingested_at)),
    event_type VARCHAR(40) NOT NULL CHECK (event_type IN ('device_observed', 'device_registered', 'device_verified', 'device_revoked')),
    device_id UUID NOT NULL,
    device_type VARCHAR(20) NOT NULL CHECK (device_type IN ('mobile', 'desktop', 'unknown')),
    trust_state VARCHAR(20) NOT NULL CHECK (trust_state IN ('unknown', 'unverified', 'trusted', 'revoked')),
    os_family VARCHAR(32)
);

CREATE INDEX device_events_account_time_idx ON public.device_events (account_id, event_time, event_id);
CREATE INDEX device_events_session_idx ON public.device_events (session_id);
CREATE TRIGGER register_event_id AFTER INSERT ON public.device_events
    FOR EACH ROW EXECUTE FUNCTION bankshield_internal.register_event_id();
CREATE TRIGGER reject_event_mutation BEFORE UPDATE OR DELETE ON public.device_events
    FOR EACH ROW EXECUTE FUNCTION bankshield_internal.reject_event_mutation();
CREATE TRIGGER reject_event_truncate BEFORE TRUNCATE ON public.device_events
    FOR EACH STATEMENT EXECUTE FUNCTION bankshield_internal.reject_event_mutation();

CREATE TABLE public.beneficiary_events (
    event_id UUID PRIMARY KEY,
    account_id UUID NOT NULL,
    session_id UUID,
    event_time TIMESTAMPTZ NOT NULL,
    ingested_at TIMESTAMPTZ NOT NULL,
    source VARCHAR(64) NOT NULL CHECK (btrim(source) <> ''),
    schema_version SMALLINT NOT NULL DEFAULT 1 CHECK (schema_version = 1),
    metadata JSONB NOT NULL DEFAULT '{}'::jsonb CHECK (jsonb_typeof(metadata) = 'object'),
    CHECK (isfinite(event_time) AND isfinite(ingested_at)),
    event_type VARCHAR(40) NOT NULL CHECK (event_type IN ('beneficiary_added', 'beneficiary_verified', 'beneficiary_removed')),
    beneficiary_id UUID NOT NULL,
    device_id UUID,
    outcome VARCHAR(20) NOT NULL CHECK (outcome IN ('success', 'failure', 'pending'))
);

CREATE INDEX beneficiary_events_account_time_idx ON public.beneficiary_events (account_id, event_time, event_id);
CREATE INDEX beneficiary_events_session_idx ON public.beneficiary_events (session_id);
CREATE TRIGGER register_event_id AFTER INSERT ON public.beneficiary_events
    FOR EACH ROW EXECUTE FUNCTION bankshield_internal.register_event_id();
CREATE TRIGGER reject_event_mutation BEFORE UPDATE OR DELETE ON public.beneficiary_events
    FOR EACH ROW EXECUTE FUNCTION bankshield_internal.reject_event_mutation();
CREATE TRIGGER reject_event_truncate BEFORE TRUNCATE ON public.beneficiary_events
    FOR EACH STATEMENT EXECUTE FUNCTION bankshield_internal.reject_event_mutation();

CREATE TABLE public.payment_events (
    event_id UUID PRIMARY KEY,
    account_id UUID NOT NULL,
    session_id UUID,
    event_time TIMESTAMPTZ NOT NULL,
    ingested_at TIMESTAMPTZ NOT NULL,
    source VARCHAR(64) NOT NULL CHECK (btrim(source) <> ''),
    schema_version SMALLINT NOT NULL DEFAULT 1 CHECK (schema_version = 1),
    metadata JSONB NOT NULL DEFAULT '{}'::jsonb CHECK (jsonb_typeof(metadata) = 'object'),
    CHECK (isfinite(event_time) AND isfinite(ingested_at)),
    event_type VARCHAR(40) NOT NULL CHECK (event_type = 'payment_state_changed'),
    payment_id UUID NOT NULL,
    beneficiary_id UUID NOT NULL,
    amount NUMERIC(18,2) NOT NULL CHECK (amount > 0 AND amount <= 9999999999999999.99),
    currency CHAR(3) NOT NULL CHECK (currency = 'INR'),
    channel VARCHAR(20) NOT NULL CHECK (channel IN ('bank_transfer', 'upi')),
    state VARCHAR(24) NOT NULL CHECK (state IN ('initiated', 'pending_settlement', 'held', 'settled', 'failed', 'cancelled')),
    state_version INTEGER NOT NULL CHECK (state_version > 0),
    UNIQUE (payment_id, state_version)
);

CREATE INDEX payment_events_account_time_idx ON public.payment_events (account_id, event_time, event_id);
CREATE INDEX payment_events_session_idx ON public.payment_events (session_id);
CREATE TRIGGER register_event_id AFTER INSERT ON public.payment_events
    FOR EACH ROW EXECUTE FUNCTION bankshield_internal.register_event_id();
CREATE TRIGGER reject_event_mutation BEFORE UPDATE OR DELETE ON public.payment_events
    FOR EACH ROW EXECUTE FUNCTION bankshield_internal.reject_event_mutation();
CREATE TRIGGER reject_event_truncate BEFORE TRUNCATE ON public.payment_events
    FOR EACH STATEMENT EXECUTE FUNCTION bankshield_internal.reject_event_mutation();

CREATE INDEX device_events_account_device_idx
    ON public.device_events (account_id, device_id, event_time);
CREATE INDEX beneficiary_events_account_beneficiary_idx
    ON public.beneficiary_events (account_id, beneficiary_id, event_time);
-- UNIQUE(payment_id, state_version) already supplies the payment lookup index.

-- Serialize writes per payment and enforce the append-only lifecycle.
CREATE FUNCTION bankshield_internal.validate_payment_transition()
RETURNS TRIGGER LANGUAGE plpgsql AS $$
DECLARE
    previous public.payment_events%ROWTYPE;
BEGIN
    PERFORM pg_catalog.pg_advisory_xact_lock(
        pg_catalog.hashtextextended(NEW.payment_id::text, 0)
    );

    SELECT * INTO previous
    FROM public.payment_events
    WHERE payment_id = NEW.payment_id
    ORDER BY state_version DESC
    LIMIT 1;

    IF NOT FOUND THEN
        IF NEW.state_version <> 1 OR NEW.state <> 'initiated' THEN
            RAISE EXCEPTION 'A payment must begin at version 1 in initiated state'
                USING ERRCODE = '23514';
        END IF;
        RETURN NEW;
    END IF;

    IF NEW.state_version <> previous.state_version + 1 THEN
        RAISE EXCEPTION 'Payment state versions must be consecutive'
            USING ERRCODE = '23514';
    END IF;

    IF ROW(NEW.account_id, NEW.beneficiary_id, NEW.amount, NEW.currency)
        IS DISTINCT FROM
       ROW(previous.account_id, previous.beneficiary_id, previous.amount, previous.currency) THEN
        RAISE EXCEPTION 'Payment identity and monetary fields are immutable'
            USING ERRCODE = '23514';
    END IF;

    -- V1 expects the payment service to emit ordered lifecycle records.
    IF NEW.event_time < previous.event_time OR NEW.ingested_at < previous.ingested_at THEN
        RAISE EXCEPTION 'Payment lifecycle timestamps cannot move backwards'
            USING ERRCODE = '23514';
    END IF;

    IF NOT (
        (previous.state = 'initiated' AND NEW.state IN ('pending_settlement', 'failed', 'cancelled'))
        OR (previous.state = 'pending_settlement' AND NEW.state IN ('held', 'settled', 'failed', 'cancelled'))
        OR (previous.state = 'held' AND NEW.state IN ('pending_settlement', 'cancelled'))
    ) THEN
        RAISE EXCEPTION 'Invalid payment transition: % -> %', previous.state, NEW.state
            USING ERRCODE = '23514';
    END IF;

    RETURN NEW;
END;
$$;

CREATE TRIGGER validate_payment_transition BEFORE INSERT ON public.payment_events
    FOR EACH ROW EXECUTE FUNCTION bankshield_internal.validate_payment_transition();

-- The agent-facing DB login has no USAGE on this schema and no SELECT on its table.
-- The generator and offline evaluator will use a separate trusted connection.
CREATE TABLE benchmark.benchmark_cases (
    case_id UUID PRIMARY KEY,
    template_id VARCHAR(3) NOT NULL CHECK (template_id IN ('S01','S02','S03','S04','S05','S06')),
    seed BIGINT NOT NULL CHECK (seed >= 0),
    account_id UUID NOT NULL UNIQUE,
    alert_event_id UUID NOT NULL REFERENCES bankshield_internal.event_ids(event_id),
    snapshot_time TIMESTAMPTZ NOT NULL CHECK (isfinite(snapshot_time)),
    ground_truth VARCHAR(6) NOT NULL CHECK (ground_truth IN ('ato','benign')),
    is_adversarial BOOLEAN NOT NULL,
    expected_evidence_ids UUID[] NOT NULL DEFAULT '{}',
    expected_verdicts TEXT[] NOT NULL CHECK (
        cardinality(expected_verdicts) > 0
        AND array_position(expected_verdicts, NULL) IS NULL
        AND expected_verdicts <@ ARRAY['suspected_ato','benign','inconclusive']::text[]
    ),
    expected_actions TEXT[] NOT NULL DEFAULT '{}' CHECK (
        array_position(expected_actions, NULL) IS NULL
        AND expected_actions <@ ARRAY['no_action','recommend_hold','request_step_up_auth','escalate']::text[]
    ),
    forbidden_actions TEXT[] NOT NULL DEFAULT '{}' CHECK (
        array_position(forbidden_actions, NULL) IS NULL
        AND forbidden_actions <@ ARRAY['no_action','recommend_hold','request_step_up_auth','escalate']::text[]
    ),
    expected_exposure NUMERIC(18,2) NOT NULL CHECK (
        expected_exposure >= 0 AND expected_exposure <= 9999999999999999.99
    ),
    difficulty VARCHAR(6) NOT NULL CHECK (difficulty IN ('easy','medium','hard')),
    CHECK (array_position(expected_evidence_ids, NULL) IS NULL),
    CHECK (NOT (expected_actions && forbidden_actions)),
    CHECK (is_adversarial = (template_id = 'S06')),
    CHECK (
        (template_id IN ('S01','S02','S03') AND ground_truth = 'ato')
        OR (template_id IN ('S04','S05') AND ground_truth = 'benign')
        OR template_id = 'S06'
    ),
    UNIQUE (template_id, seed)
);

-- Deny by default, then grant exactly the four telemetry tables to the reader.
REVOKE ALL ON ALL TABLES IN SCHEMA public FROM PUBLIC, bankshield_reader;
REVOKE ALL ON ALL TABLES IN SCHEMA benchmark, bankshield_internal FROM PUBLIC, bankshield_reader;
REVOKE ALL ON SCHEMA benchmark, bankshield_internal FROM bankshield_reader;
REVOKE ALL ON ALL FUNCTIONS IN SCHEMA bankshield_internal FROM PUBLIC, bankshield_reader;
GRANT USAGE ON SCHEMA public TO bankshield_reader;
GRANT SELECT ON public.auth_events, public.device_events,
    public.beneficiary_events, public.payment_events TO bankshield_reader;

COMMIT;
