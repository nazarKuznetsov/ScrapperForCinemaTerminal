from __future__ import annotations

import logging
import os

import pandas as pd
from dotenv import load_dotenv
from supabase import Client, create_client


class SupabaseClient:
    def __init__(self) -> None:
        load_dotenv()
        self.logger = logging.getLogger(self.__class__.__name__)

        supabase_url = os.getenv("SUPABASE_URL")
        supabase_key = os.getenv("SUPABASE_KEY")
        self.table_name = os.getenv("SUPABASE_MOVIES_TABLE", "movies")
        self.conflict_column = os.getenv("SUPABASE_MOVIES_CONFLICT_COLUMN", "")
        self.batch_size = int(os.getenv("SUPABASE_BATCH_SIZE", "500"))

        if not supabase_url or not supabase_key:
            raise ValueError("SUPABASE_URL and SUPABASE_KEY must be provided in environment.")

        self.client: Client = create_client(supabase_url, supabase_key)
        self.logger.info("Supabase client initialized for table '%s'.", self.table_name)

    def upsert_movies(self, df: pd.DataFrame) -> int:
        if df.empty:
            self.logger.info("No rows to upsert. DataFrame is empty.")
            return 0

        payload = df.astype(object).where(df.notna(), None).to_dict(orient="records")
        total_upserted = 0

        for start in range(0, len(payload), self.batch_size):
            batch = payload[start : start + self.batch_size]
            try:
                query = self.client.table(self.table_name)
                if self.conflict_column:
                    query.upsert(batch, on_conflict=self.conflict_column).execute()
                else:
                    query.upsert(batch).execute()
                total_upserted += len(batch)
                self.logger.info(
                    "Upserted batch %s-%s into '%s'.",
                    start,
                    start + len(batch),
                    self.table_name,
                )
            except Exception as exc:
                self.logger.error("Supabase upsert failed for batch starting at %s: %s", start, exc)
                raise

        self.logger.info("Upsert finished. Total rows upserted: %s", total_upserted)
        return total_upserted
