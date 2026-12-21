-- Let the bot's API key use the tables it writes.
--
-- New Supabase projects no longer grant the API roles access to tables
-- created in the SQL editor, so the bot's writes failed with
-- "permission denied for table trade_fills" (code 42501) on Dec 21 2026,
-- and the pause switch (bot_control) could not be read.
-- service_role is the key GitHub Actions uses; anon/authenticated match the
-- read/insert/update policies in 20261218000000_trade_history.sql.
-- Nobody gets DELETE. Safe to run more than once.

grant select, insert, update on public.trade_fills, public.trade_decisions, public.equity_snapshots
    to service_role, anon, authenticated;

-- bot_control holds the Telegram /pause switch (see README). Only the bot's
-- service_role key may change it.
create table if not exists public.bot_control (
    key text primary key,
    value text not null,
    updated_at timestamptz not null default now()
);
alter table public.bot_control enable row level security;
grant select, insert, update on public.bot_control to service_role;
