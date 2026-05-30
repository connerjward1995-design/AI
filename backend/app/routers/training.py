"""
Enhanced Training router with async job processing.
"""

from fastapi import APIRouter, status, HTTPException, UploadFile, File, BackgroundTasks
from pydantic import BaseModel
from typing import List, Optional
from enum import Enum
from datetime import datetime
from uuid import uuid4
import asyncio
from app.services.cache_service import cache_service
from app.utils.logger import logger

router = APIRouter()


# Enums
class TrainingStatus(str, Enum):
    """Training job status."""
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


# Pydantic models
class TrainingJobRequest(BaseModel):
    """Training job request."""
    model_name: str
    dataset_name: str
    epochs: int = 10
    batch_size: int = 32
    learning_rate: float = 0.001
    hyperparameters: dict = {}


class TrainingJobResponse(BaseModel):
    """Training job response."""
    job_id: str
    model_name: str
    status: TrainingStatus
    progress: float
    created_at: datetime
    updated_at: datetime
    estimated_completion: Optional[datetime] = None


class TrainingModel(BaseModel):
    """Trained model info."""
    id: str
    name: str
    version: str
    accuracy: float
    size: float
    created_at: datetime
    parameters: dict


# In-memory storage with caching
training_jobs = {}
trained_models = {}


async def simulate_training(job_id: str, epochs: int):
    """Simulate model training process."""
    try:
        for epoch in range(epochs):
            progress = (epoch + 1) / epochs
            
            # Update job status in cache
            job = training_jobs.get(job_id)
            if job:
                job.status = TrainingStatus.RUNNING
                job.progress = progress
                job.updated_at = datetime.utcnow()
                await cache_service.set(f"training:{job_id}", {
                    "status": job.status.value,
                    "progress": progress,
                    "epoch": epoch + 1
                })
            
            logger.info(f"Training job {job_id}: {progress*100:.1f}% complete")
            await asyncio.sleep(2)  # Simulate work
        
        # Mark as completed
        if job:
            job.status = TrainingStatus.COMPLETED
            job.progress = 1.0
            job.updated_at = datetime.utcnow()
            
            # Save model info
            model_id = str(uuid4())
            trained_models[model_id] = TrainingModel(
                id=model_id,
                name=job.model_name,
                version="1.0.0",
                accuracy=0.95,  # Simulated accuracy
                size=1024.0,
                created_at=datetime.utcnow(),
                parameters={"epochs": epochs}
            )
            
            await cache_service.set(f"training:{job_id}", {
                "status": TrainingStatus.COMPLETED.value,
                "progress": 1.0,
                "model_id": model_id
            })
            
            logger.info(f"Training job {job_id} completed")
    
    except Exception as e:
        logger.error(f"Training job {job_id} failed: {e}", exc_info=True)
        if job_id in training_jobs:
            training_jobs[job_id].status = TrainingStatus.FAILED


@router.post("/training/start", response_model=TrainingJobResponse, status_code=status.HTTP_202_ACCEPTED)
async def start_training(request: TrainingJobRequest, background_tasks: BackgroundTasks):
    """Start a new training job."""
    try:
        job_id = str(uuid4())
        now = datetime.utcnow()
        
        job = TrainingJobResponse(
            job_id=job_id,
            model_name=request.model_name,
            status=TrainingStatus.PENDING,
            progress=0.0,
            created_at=now,
            updated_at=now
        )
        
        training_jobs[job_id] = job
        
        # Cache the job
        await cache_service.set(f"training:{job_id}", {
            "status": TrainingStatus.PENDING.value,
            "progress": 0.0,
            "model_name": request.model_name
        }, ttl=86400)
        
        # Queue background training task
        background_tasks.add_task(simulate_training, job_id, request.epochs)
        
        logger.info(f"Training job started: {job_id}")
        return job
        
    except Exception as e:
        logger.error(f"Failed to start training: {e}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to start training job"
        )


@router.get("/training/status/{job_id}", response_model=TrainingJobResponse, status_code=status.HTTP_200_OK)
async def get_training_status(job_id: str):
    """Get training job status."""
    try:
        if job_id not in training_jobs:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Training job not found"
            )
        
        job = training_jobs[job_id]
        
        # Check cache for updated status
        cached = await cache_service.get(f"training:{job_id}")
        if cached:
            job.progress = cached.get("progress", job.progress)
            if "status" in cached:
                job.status = TrainingStatus(cached["status"])
        
        return job
    
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error getting training status: {e}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to retrieve training status"
        )


@router.get("/training/models", response_model=List[TrainingModel], status_code=status.HTTP_200_OK)
async def list_models(skip: int = 0, limit: int = 10):
    """List all trained models."""
    try:
        models = list(trained_models.values())
        logger.info(f"Listing {len(models)} trained models")
        return models[skip:skip+limit]
    except Exception as e:
        logger.error(f"Error listing models: {e}", exc_info=True)
        return []


@router.get("/training/models/{model_id}", response_model=TrainingModel, status_code=status.HTTP_200_OK)
async def get_model(model_id: str):
    """Get model details."""
    try:
        if model_id not in trained_models:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Model not found"
            )
        
        return trained_models[model_id]
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error getting model: {e}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to retrieve model"
        )


@router.post("/training/upload-dataset", status_code=status.HTTP_202_ACCEPTED)
async def upload_dataset(file: UploadFile = File(...)):
    """Upload a training dataset."""
    try:
        dataset_id = str(uuid4())
        
        logger.info(f"Dataset uploaded: {file.filename} ({file.size} bytes)")
        
        # Cache dataset info
        await cache_service.set(f"dataset:{dataset_id}", {
            "filename": file.filename,
            "size": file.size,
            "uploaded_at": datetime.utcnow().isoformat()
        })
        
        return {
            "dataset_id": dataset_id,
            "filename": file.filename,
            "size": file.size,
            "status": "uploaded"
        }
    except Exception as e:
        logger.error(f"Error uploading dataset: {e}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to upload dataset"
        )


@router.delete("/training/models/{model_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_model(model_id: str):
    """Delete a trained model."""
    try:
        if model_id not in trained_models:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Model not found"
            )
        
        del trained_models[model_id]
        logger.info(f"Model deleted: {model_id}")
        
        return None
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error deleting model: {e}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to delete model"
        )


@router.post("/training/jobs/{job_id}/cancel", status_code=status.HTTP_200_OK)
async def cancel_training(job_id: str):
    """Cancel a training job."""
    try:
        if job_id not in training_jobs:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Training job not found"
            )
        
        job = training_jobs[job_id]
        job.status = TrainingStatus.CANCELLED
        job.updated_at = datetime.utcnow()
        
        await cache_service.set(f"training:{job_id}", {
            "status": TrainingStatus.CANCELLED.value,
            "cancelled_at": datetime.utcnow().isoformat()
        })
        
        logger.info(f"Training job cancelled: {job_id}")
        return job
    
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error cancelling training: {e}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to cancel training job"
        )
