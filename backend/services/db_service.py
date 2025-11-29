"""
Database Service - Async database operations using asyncpg
"""
import os
import asyncpg
from asyncpg import Pool
from typing import Optional, List, Any
import logging
from pgvector.asyncpg import register_vector

logger = logging.getLogger(__name__)

# Database configuration from environment or defaults
DB_HOST = os.getenv("DB_HOST", "localhost")
DB_PORT = int(os.getenv("DB_PORT", "5432"))
DB_USER = os.getenv("DB_USER", "admin")
DB_PASSWORD = os.getenv("DB_PASSWORD", "password123")
DB_NAME = os.getenv("DB_NAME", "vector_db")


class DatabaseService:
    """Async database service using asyncpg connection pool"""
    
    def __init__(self):
        self.pool: Optional[Pool] = None
    
    async def connect(self) -> None:
        """Establish database connection pool"""
        try:
            async def init_connection(conn):
                # Register pgvector type for proper numpy array handling
                await register_vector(conn)
            
            self.pool = await asyncpg.create_pool(
                host=DB_HOST,
                port=DB_PORT,
                user=DB_USER,
                password=DB_PASSWORD,
                database=DB_NAME,
                min_size=2,
                max_size=10,
                init=init_connection
            )
            logger.info(f"Connected to database {DB_NAME} at {DB_HOST}:{DB_PORT}")
        except Exception as e:
            logger.error(f"Failed to connect to database: {e}")
            raise
    
    async def disconnect(self) -> None:
        """Close database connection pool"""
        if self.pool:
            await self.pool.close()
            self.pool = None
            logger.info("Database connection pool closed")
    
    async def execute(self, query: str, *args) -> str:
        """Execute a query without returning results"""
        async with self.pool.acquire() as conn:
            return await conn.execute(query, *args)
    
    async def fetch_one(self, query: str, *args) -> Optional[asyncpg.Record]:
        """Fetch a single row"""
        async with self.pool.acquire() as conn:
            return await conn.fetchrow(query, *args)
    
    async def fetch_all(self, query: str, *args) -> List[asyncpg.Record]:
        """Fetch all rows"""
        async with self.pool.acquire() as conn:
            return await conn.fetch(query, *args)
    
    async def fetch_val(self, query: str, *args) -> Any:
        """Fetch a single value"""
        async with self.pool.acquire() as conn:
            return await conn.fetchval(query, *args)
    
    # --- Video Operations ---
    
    async def update_video_status(self, video_id: str, status: str) -> None:
        """Update video processing status"""
        await self.execute(
            "UPDATE videos SET status = $1 WHERE id = $2",
            status, video_id
        )
    
    async def update_video_output_path(self, video_id: str, output_path: str) -> None:
        """Update video output path after processing"""
        await self.execute(
            "UPDATE videos SET output_path = $1 WHERE id = $2",
            output_path, video_id
        )
    
    # --- Person Operations ---
    
    async def create_person(self) -> str:
        """Create a new person and return their UUID"""
        result = await self.fetch_val(
            "INSERT INTO persons DEFAULT VALUES RETURNING id"
        )
        return str(result)
    
    async def create_person_by_id(self, person_id: str) -> None:
        """Create a person with a specific UUID (no-op if already exists)"""
        await self.execute(
            "INSERT INTO persons (id) VALUES ($1) ON CONFLICT DO NOTHING",
            person_id
        )
    
    async def get_persons_with_appearances(self) -> List[asyncpg.Record]:
        """Get all persons with their appearances"""
        return await self.fetch_all("""
            SELECT 
                p.id as person_id,
                a.video_id,
                a.start_ts,
                a.end_ts
            FROM persons p
            LEFT JOIN appearances a ON p.id = a.person_id
            ORDER BY p.id, a.video_id, a.start_ts
        """)
    
    # --- Appearance Operations ---
    
    async def upsert_appearance(self, person_id: str, video_id: str, start_ts: float, end_ts: float) -> None:
        """Insert or update an appearance record"""
        await self.execute("""
            INSERT INTO appearances (person_id, video_id, start_ts, end_ts)
            VALUES ($1, $2, $3, $4)
            ON CONFLICT (person_id, video_id) 
            DO UPDATE SET start_ts = LEAST(appearances.start_ts, $3),
                          end_ts = GREATEST(appearances.end_ts, $4)
        """, person_id, video_id, start_ts, end_ts)
    
    async def insert_appearance(self, person_id: str, video_id: str, start_ts: float, end_ts: float) -> None:
        """Insert a new appearance record"""
        await self.execute("""
            INSERT INTO appearances (person_id, video_id, start_ts, end_ts)
            VALUES ($1, $2, $3, $4)
        """, person_id, video_id, start_ts, end_ts)
    
    # --- Anomaly Operations ---
    
    async def insert_anomaly(self, person_id: str, video_id: str, timestamp: float, anomaly_type: str) -> None:
        """Insert an anomaly record"""
        await self.execute("""
            INSERT INTO anomalies (person_id, video_id, timestamp, type)
            VALUES ($1, $2, $3, $4)
        """, person_id, video_id, timestamp, anomaly_type)
    
    async def get_anomalies_by_person(self, person_id: str) -> List[asyncpg.Record]:
        """Get all anomalies for a specific person"""
        return await self.fetch_all("""
            SELECT video_id, timestamp, type
            FROM anomalies
            WHERE person_id = $1
            ORDER BY timestamp
        """, person_id)
    
    # --- Gallery Embedding Operations ---
    
    async def load_gallery_embeddings(self) -> List[asyncpg.Record]:
        """Load all gallery embeddings from database"""
        return await self.fetch_all("""
            SELECT person_id, embedding
            FROM embedding_gallery
            ORDER BY person_id, created_at
        """)
    
    async def save_gallery_embedding(self, person_id: str, timestamp: float, embedding: List[float]) -> None:
        """Save a gallery embedding for a person"""
        await self.execute("""
            INSERT INTO embedding_gallery (person_id, timestamp, embedding)
            VALUES ($1, $2, $3)
        """, person_id, timestamp, embedding)
    
    async def get_person_ids(self) -> List[str]:
        """Get all existing person IDs"""
        rows = await self.fetch_all("SELECT id FROM persons")
        return [str(row['id']) for row in rows]


# Singleton instance for main.py
db_service = DatabaseService()

