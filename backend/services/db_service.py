import asyncpg
from typing import Optional
from contextlib import asynccontextmanager
import os

class DatabaseService:
    def __init__(self):
        self.pool: Optional[asyncpg.Pool] = None
        self.host = os.getenv("DB_HOST", "localhost")
        self.port = int(os.getenv("DB_PORT", "5432"))
        self.user = os.getenv("DB_USER", "admin")
        self.password = os.getenv("DB_PASSWORD", "password123")
        self.database = os.getenv("DB_NAME", "vector_db")
    
    async def connect(self):
        """Initialize the connection pool"""
        if self.pool is None:
            self.pool = await asyncpg.create_pool(
                host=self.host,
                port=self.port,
                user=self.user,
                password=self.password,
                database=self.database,
                min_size=2,
                max_size=10
            )
            print(f"✅ Database connection pool established to {self.host}:{self.port}/{self.database}")
    
    async def disconnect(self):
        """Close the connection pool"""
        if self.pool:
            await self.pool.close()
            self.pool = None
            print("✅ Database connection pool closed")
    
    @asynccontextmanager
    async def get_connection(self):
        """Context manager to get a connection from the pool"""
        if self.pool is None:
            await self.connect()
        async with self.pool.acquire() as connection:
            yield connection
    
    async def execute(self, query: str, *args):
        """Execute a query without returning results"""
        async with self.get_connection() as conn:
            return await conn.execute(query, *args)
    
    async def fetch_one(self, query: str, *args):
        """Fetch a single row"""
        async with self.get_connection() as conn:
            return await conn.fetchrow(query, *args)
    
    async def fetch_all(self, query: str, *args):
        """Fetch multiple rows"""
        async with self.get_connection() as conn:
            return await conn.fetch(query, *args)
    
    async def update_video_status(self, video_id: str, status: str):
        """Update the status of a video by ID"""
        await self.execute(
            """
            UPDATE videos
            SET status = $1
            WHERE id = $2
            """,
            status,
            video_id
        )

# Singleton instance
db_service = DatabaseService()

