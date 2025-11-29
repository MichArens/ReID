-- Enable pgvector extension for embedding storage
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TYPE video_status AS ENUM ('processing', 'completed', 'failed');

CREATE TABLE videos (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    file_path TEXT NOT NULL,
    original_filename TEXT,
    output_path TEXT,
    status video_status NOT NULL DEFAULT 'processing',
    created_at TIMESTAMP WITH TIME ZONE DEFAULT NOW()
);

CREATE TABLE persons (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    created_at TIMESTAMP WITH TIME ZONE DEFAULT NOW()
);

CREATE TABLE appearances (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    person_id UUID REFERENCES persons(id) ON DELETE CASCADE,
    video_id UUID REFERENCES videos(id) ON DELETE CASCADE,
    start_ts FLOAT NOT NULL, -- Using FLOAT for seconds (e.g., 2.0, 5.4)
    end_ts FLOAT NOT NULL,
    created_at TIMESTAMP WITH TIME ZONE DEFAULT NOW()
);

CREATE TABLE anomalies (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    person_id UUID REFERENCES persons(id) ON DELETE CASCADE,
    video_id UUID REFERENCES videos(id) ON DELETE CASCADE,
    timestamp FLOAT NOT NULL,
    type TEXT NOT NULL,
    created_at TIMESTAMP WITH TIME ZONE DEFAULT NOW()
);

CREATE TABLE embedding_gallery (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    person_id UUID REFERENCES persons(id) ON DELETE CASCADE NOT NULL,
    timestamp FLOAT NOT NULL,
    embedding vector(512) NOT NULL,
    created_at TIMESTAMP WITH TIME ZONE DEFAULT NOW()
);

CREATE INDEX ON embedding_gallery USING hnsw (embedding vector_cosine_ops);
CREATE INDEX idx_appearances_person_id ON appearances(person_id);
CREATE INDEX idx_appearances_video_id ON appearances(video_id);
CREATE INDEX idx_anomalies_person_id ON anomalies(person_id);
CREATE INDEX idx_anomalies_video_id ON anomalies(video_id);
CREATE INDEX idx_embedding_gallery_person_id ON embedding_gallery(person_id);
CREATE INDEX idx_videos_status ON videos(status);