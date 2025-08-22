from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
import asyncio
import json
from openai import AsyncOpenAI
from kokoro import KPipeline
import os
import base64
import numpy as np
import time
import re
from dotenv import load_dotenv
from concurrent.futures import ThreadPoolExecutor
import logging

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

load_dotenv()

if not os.getenv("OPENAI_API_KEY"):
    raise ValueError("OPENAI_API_KEY environment variable is required")
    
app = FastAPI(title="Voice Interview Platform")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"]
)

# Optimized OpenAI client
openai_client = AsyncOpenAI(
    timeout=3,
    max_retries=3
)

# Initialize TTS pipeline
tts_pipeline = KPipeline(lang_code='a')
tts_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="voice_synthesis")

class ConversationManager:
    def __init__(self):
        self.sessions = {}
        self.max_history = 6

    def get_conversation_history(self, session_id: str):
        """Get conversation history for session"""
        if session_id not in self.sessions:
            self.sessions[session_id] = [{
                "role": "system",
                "content": "You are conducting a professional interview. Ask relevant questions and provide constructive feedback. Keep responses conversational and under 12 words when possible."
            }]
        return self.sessions[session_id]

    def add_exchange(self, session_id: str, user_message: str, assistant_response: str):
        """Add conversation exchange with memory management"""
        if session_id not in self.sessions:
            return

        history = self.get_conversation_history(session_id)
        history.append({"role": "user", "content": user_message})
        history.append({"role": "assistant", "content": assistant_response})

        # Keep only system + last 4 messages for performance
        if len(history) > 5:
            history = [history[0]] + history[-4:]

        self.sessions[session_id] = history
        logger.info(f"💬 Session {session_id}: {len(history)} messages")

    def remove_session(self, session_id: str):
        """Clean up session data"""
        if session_id in self.sessions:
            del self.sessions[session_id]
            logger.info(f"🗑️ Session cleanup: {session_id}")

conversation_manager = ConversationManager()

class VoiceSynthesizer:
    def __init__(self):
        self.processing_cache = {}
        self.active_sessions = set()

    def get_cache_key(self, text: str) -> str:
        return hash(text.lower().strip())

    def is_session_active(self, session_id: str) -> bool:
        return session_id in self.active_sessions

    def add_session(self, session_id: str):
        self.active_sessions.add(session_id)
        logger.info(f"🎵 Voice session started: {session_id}")

    def remove_session(self, session_id: str):
        if session_id in self.active_sessions:
            self.active_sessions.remove(session_id)
            logger.info(f"🔇 Voice session ended: {session_id}")

    async def generate_voice_response(self, text: str, websocket: WebSocket, chunk_id: int, session_id: str):
        """Generate voice response with caching"""
        try:
            if not self.is_session_active(session_id):
                logger.warning(f"⚠️ Voice generation cancelled - session {session_id} inactive")
                return

            if len(text.strip()) <= 1:
                logger.warning(f"⚠️ Skipping minimal text: '{text}'")
                return

            start_time = time.time()

            # Check cache first
            cache_key = self.get_cache_key(text)
            if cache_key in self.processing_cache:
                audio_b64 = self.processing_cache[cache_key]
                logger.info(f"⚡ Cache hit for chunk {chunk_id}")
            else:
                # Generate TTS
                def generate_tts():
                    try:
                        generator = tts_pipeline(text, voice='af_heart')
                        for _, _, audio_chunk in generator:
                            return audio_chunk
                    except Exception as e:
                        logger.error(f"TTS generation error: {e}")
                        return None

                # Generate with timeout
                loop = asyncio.get_event_loop()
                try:
                    audio_chunk = await asyncio.wait_for(
                        loop.run_in_executor(tts_executor, generate_tts),
                        timeout=10.0
                    )
                except asyncio.TimeoutError:
                    logger.error(f"❌ TTS timeout for chunk {chunk_id}")
                    return

                if audio_chunk is None:
                    logger.error(f"❌ TTS failed for chunk {chunk_id}")
                    return

                # Check if session still active
                if not self.is_session_active(session_id):
                    logger.warning(f"⚠️ TTS completed but session {session_id} inactive")
                    return

                # Process audio
                audio_np = audio_chunk.detach().cpu().numpy()
                if audio_np.dtype == np.float32:
                    audio_np = (audio_np * 32767).astype(np.int16)
                audio_bytes = audio_np.tobytes()
                audio_b64 = base64.b64encode(audio_bytes).decode('utf-8')

                # Cache for repeated phrases
                if len(self.processing_cache) < 30:
                    self.processing_cache[cache_key] = audio_b64

            generation_time = time.time() - start_time
            logger.info(f"⚡ Voice chunk {chunk_id} generated in {generation_time:.3f}s")

            # Final check before sending
            if not self.is_session_active(session_id):
                logger.warning(f"⚠️ Voice ready but session {session_id} inactive")
                return

            # Send audio chunk
            await websocket.send_text(json.dumps({
                "type": "audio_stream_chunk",
                "audio": audio_b64,
                "text": text,
                "chunk_id": chunk_id,
                "session_id": session_id,
                "generation_time": round(generation_time * 1000, 2),
                "timestamp": time.time()
            }))

        except Exception as e:
            logger.error(f"❌ Voice generation error for chunk {chunk_id}: {e}")

    def clear_cache(self):
        self.processing_cache.clear()
        logger.info("🗑️ Voice cache cleared")

voice_synthesizer = VoiceSynthesizer()

def smart_text_chunking(text: str):
    """Smart text chunking for optimal audio processing"""
    if len(text) <= 40:
        return [text.strip()] if text.strip() else []

    if len(text) <= 100:
        sentences = re.split(r'([.!?]+\s)', text)
        chunks = []
        current = ""
        
        for part in sentences:
            current += part
            if any(p in part for p in '.!?') and len(current.strip()) > 15:
                chunks.append(current.strip())
                current = ""
        
        if current.strip():
            chunks.append(current.strip())
        
        if len(chunks) > 2:
            return [text.strip()]
        
        return chunks if chunks else [text.strip()]

    return [text.strip()]

async def process_interview_response(user_text: str, websocket: WebSocket, session_id: str):
    """Process user response and generate interviewer reply"""
    pipeline_start = time.time()
    
    try:
        if not voice_synthesizer.is_session_active(session_id):
            logger.warning(f"⚠️ Processing cancelled - session {session_id} inactive")
            return

        logger.info(f"🚀 Processing response: '{user_text}'")

        # Get conversation history
        conversation_history = conversation_manager.get_conversation_history(session_id)
        current_messages = conversation_history + [{"role": "user", "content": user_text}]

        # Notify processing start
        await websocket.send_text(json.dumps({
            "type": "processing_start",
            "message": "Processing your response...",
            "timestamp": time.time()
        }))

        # Generate response with OpenAI
        llm_start = time.time()
        try:
            llm_stream = await openai_client.chat.completions.create(
                model="gpt-4o-mini",
                messages=current_messages,
                stream=True,
                max_tokens=30,
                temperature=0.2,
                top_p=0.8,
                frequency_penalty=0.1,
                presence_penalty=0,
                timeout=3.0
            )

            # Collect response
            full_response = ""
            first_token_time = None
            
            async for chunk in llm_stream:
                if not voice_synthesizer.is_session_active(session_id):
                    logger.warning(f"⚠️ Response generation cancelled - session {session_id} inactive")
                    return

                if chunk.choices and len(chunk.choices) > 0 and chunk.choices[0].delta.content:
                    content = chunk.choices[0].delta.content
                    full_response += content

                    if first_token_time is None:
                        first_token_time = time.time()
                        first_token_latency = first_token_time - llm_start
                        logger.info(f"⚡ First token in {first_token_latency:.3f}s")
                        
                        await websocket.send_text(json.dumps({
                            "type": "first_token",
                            "latency": round(first_token_latency * 1000, 2),
                            "timestamp": time.time()
                        }))

        except asyncio.TimeoutError:
            logger.error(f"⏰ Response timeout for session {session_id}")
            await websocket.send_text(json.dumps({
                "type": "error",
                "message": "Response timeout",
                "timestamp": time.time()
            }))
            return

        llm_time = time.time() - llm_start
        logger.info(f"💭 Response generated in {llm_time:.3f}s: '{full_response}'")

        if not voice_synthesizer.is_session_active(session_id):
            logger.warning(f"⚠️ Processing cancelled after response - session {session_id} inactive")
            return

        # Add to conversation memory
        conversation_manager.add_exchange(session_id, user_text, full_response)

        # Chunk text for audio processing
        chunks = smart_text_chunking(full_response)
        logger.info(f"🧩 Audio chunks ({len(chunks)}): {chunks}")

        # Generate voice responses sequentially
        if chunks and voice_synthesizer.is_session_active(session_id):
            tts_start = time.time()
            
            for chunk_id, chunk_text in enumerate(chunks):
                if chunk_text.strip() and voice_synthesizer.is_session_active(session_id):
                    chunk_start_time = time.time()
                    await voice_synthesizer.generate_voice_response(
                        chunk_text, websocket, chunk_id, session_id
                    )
                    chunk_time = time.time() - chunk_start_time
                    logger.info(f"✅ Voice chunk {chunk_id} completed in {chunk_time:.3f}s")
                else:
                    logger.info(f"⚠️ Skipping chunk {chunk_id} - session inactive")
                    break

            total_tts_time = time.time() - tts_start
            logger.info(f"🎵 All voice generation completed in {total_tts_time:.3f}s")

        # Processing completion
        if voice_synthesizer.is_session_active(session_id):
            total_time = time.time() - pipeline_start
            logger.info(f"🏁 Processing completed in {total_time:.3f}s")
            
            await websocket.send_text(json.dumps({
                "type": "response_complete",
                "full_response": full_response,
                "total_time": round(total_time * 1000, 2),
                "llm_time": round(llm_time * 1000, 2),
                "chunk_count": len(chunks),
                "conversation_length": len(conversation_manager.get_conversation_history(session_id)),
                "session_id": session_id,
                "timestamp": time.time()
            }))

    except Exception as e:
        logger.error(f"❌ Processing error for session {session_id}: {e}")
        import traceback
        traceback.print_exc()
        
        if voice_synthesizer.is_session_active(session_id):
            await websocket.send_text(json.dumps({
                "type": "error",
                "message": "Processing error occurred",
                "timestamp": time.time()
            }))

@app.websocket("/ultra-fast-memory")
async def interview_websocket(websocket: WebSocket):
    session_id = f"session_{int(time.time())}_{hash(str(websocket)) % 10000}"
    await websocket.accept()
    
    # Add session to active sessions
    voice_synthesizer.add_session(session_id)
    logger.info(f"🔗 New interview session: {session_id}")
    
    await websocket.send_text(json.dumps({
        "type": "connection_ready",
        "message": "Interview platform ready!",
        "session_id": session_id,
        "timestamp": time.time(),
        "features": [
            "voice_responses",
            "real_time_processing",
            "conversation_memory",
            "optimized_performance"
        ]
    }))

    try:
        while True:
            if not voice_synthesizer.is_session_active(session_id):
                logger.info(f"🛑 Session {session_id} inactive, closing connection")
                break

            user_text = await websocket.receive_text()
            if not user_text or user_text.strip() in ['undefined', '', 'null']:
                continue

            user_text = user_text.strip()
            logger.info(f"🎤 User ({session_id}): {user_text}")

            # Process user response
            await process_interview_response(user_text, websocket, session_id)

    except WebSocketDisconnect as disconnect:
        if disconnect.code == 1000:
            logger.info(f"✅ Normal disconnect for {session_id}: {disconnect.reason or 'User ended session'}")
        elif disconnect.code == 1001:
            logger.info(f"🔄 Client navigated away: {session_id}")
        elif disconnect.code == 1006:
            logger.info(f"🔌 Connection lost for {session_id}")
        else:
            logger.info(f"🔌 Unexpected disconnect for {session_id}: code={disconnect.code}")

    except Exception as e:
        logger.error(f"❌ WebSocket error for {session_id}: {e}")

    finally:
        # Clean up session data
        logger.info(f"🧹 Cleaning up session: {session_id}")
        voice_synthesizer.remove_session(session_id)
        conversation_manager.remove_session(session_id)
        
        try:
            await websocket.close(code=1000, reason="Session cleanup")
        except:
            pass

# Health and management endpoints
@app.get("/health")
async def health_check():
    return {
        "status": "ready",
        "features": [
            "voice_synthesis",
            "real_time_processing",
            "conversation_memory",
            "session_management"
        ],
        "active_sessions": len(conversation_manager.sessions),
        "voice_sessions": len(voice_synthesizer.active_sessions),
        "cache_size": len(voice_synthesizer.processing_cache),
        "timestamp": time.time()
    }

@app.get("/sessions")
async def get_active_sessions():
    """Get all active sessions"""
    return {
        "conversation_sessions": list(conversation_manager.sessions.keys()),
        "voice_sessions": list(voice_synthesizer.active_sessions),
        "total_sessions": len(conversation_manager.sessions),
        "timestamp": time.time()
    }

@app.post("/clear-cache")
async def clear_cache():
    """Clear voice synthesis cache"""
    voice_synthesizer.clear_cache()
    return {
        "status": "cache_cleared",
        "timestamp": time.time()
    }

@app.get("/performance")
async def get_performance_stats():
    """Get performance statistics"""
    return {
        "cache_size": len(voice_synthesizer.processing_cache),
        "active_sessions": len(conversation_manager.sessions),
        "voice_sessions": len(voice_synthesizer.active_sessions),
        "openai_timeout": openai_client.timeout,
        "thread_pool_workers": tts_executor._max_workers,
        "timestamp": time.time()
    }

if __name__ == "__main__":
    import uvicorn
    logger.info("🚀 Starting Voice Interview Platform...")
    logger.info("🎵 Real-time voice synthesis enabled")
    logger.info("💬 Conversation memory active")
    logger.info("⚡ Optimized for sub-2 second responses")
    
    # Get port from environment (Railway sets this)
    port = int(os.environ.get("PORT", 8000))
    
    try:
        uvicorn.run(
            app,
            host="0.0.0.0",
            port=port,
            log_level="info",
            access_log=True
        )
    except KeyboardInterrupt:
        logger.info("🛑 Server shutdown requested")
    finally:
        logger.info("🧹 Performing cleanup...")
        tts_executor.shutdown(wait=True)
        logger.info("✅ Shutdown complete")
