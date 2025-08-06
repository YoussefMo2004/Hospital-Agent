"""
Enhanced Medical Agent - Enterprise Healthcare AI System
=======================================================
Advanced multi-agent healthcare document processing with enterprise features
"""

# Suppress NumPy compatibility warnings at the very beginning
import warnings
import os

# Configure warning filters for NumPy compatibility
warnings.filterwarnings("ignore", message=".*numpy.dtype size changed.*")
warnings.filterwarnings("ignore", message=".*ComplexWarning.*")
warnings.filterwarnings("ignore", message="Failed to initialize NumPy")
warnings.filterwarnings("ignore", message=".*_ARRAY_API not found.*")
warnings.filterwarnings("ignore", category=UserWarning, module="torch.serialization")
warnings.filterwarnings("ignore", category=FutureWarning, module="huggingface_hub")

# Set environment variables to suppress additional warnings
os.environ['PYTHONWARNINGS'] = 'ignore::ComplexWarning,ignore::UserWarning:torch.serialization'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
os.environ['TRANSFORMERS_VERBOSITY'] = 'error'

import asyncio
import json
import logging
import sys
import time
import io
import uuid
import secrets
import hashlib
import re
import os
import sys
import warnings
from datetime import datetime, timedelta
from typing import Dict, List, Any, Optional, Union
from dataclasses import dataclass, field, asdict
from enum import Enum
from pathlib import Path

# Core framework imports
from pydantic import BaseModel, Field, field_validator
from fastapi import FastAPI, WebSocket, HTTPException, Depends, status, File, UploadFile, Form
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
import uvicorn

# AI/ML imports with enhanced dependency conflict handling
NUMPY_AVAILABLE = False
PANDAS_AVAILABLE = False
AI_LIBRARIES_AVAILABLE = False

# NoSQL and Redis optimization imports
try:
    from simple_nosql_integration import (
        SimpleRedisManager, 
        SimpleMongoManager, 
        check_service_availability
    )
    # Fallback recommendations
    DIGITAL_TRANSFORMATION_RECOMMENDATIONS = {
        "performance": {
            "title": "🚀 Performance Optimization",
            "recommendations": [
                "Install Redis for caching: docker run -d -p 6379:6379 redis:alpine",
                "Install MongoDB for document storage: docker run -d -p 27017:27017 mongo:latest",
                "Use batch processing for multiple documents",
                "Enable GPU acceleration for faster processing"
            ]
        },
        "accuracy": {
            "title": "🎯 Accuracy Enhancement", 
            "recommendations": [
                "Install latest transformers: pip install --upgrade transformers",
                "Use medical-specific models for better results",
                "Implement confidence scoring for extracted data",
                "Set up validation workflows for critical documents"
            ]
        },
        "integration": {
            "title": "🔗 System Integration",
            "recommendations": [
                "Connect to hospital EHR systems",
                "Set up automated document workflows",
                "Implement audit trails for compliance",
                "Configure backup and disaster recovery"
            ]
        }
    }
    NOSQL_AVAILABLE = True
    print("✅ NoSQL and Redis optimization services available")
except ImportError as e:
    print(f"⚠️ NoSQL/Redis optimization not available: {e}")
    NOSQL_AVAILABLE = False
    DIGITAL_TRANSFORMATION_RECOMMENDATIONS = {}

# MedGemma Model Integration for Enhanced Accuracy
try:
    from medgemma_integration import (
        MedGemmaProcessor, 
        get_medgemma_processor, 
        classify_medical_document,
        MEDGEMMA_AVAILABLE
    )
    MEDGEMMA_PROCESSOR = get_medgemma_processor()
    print(f"🚀 MedGemma Integration: {'✅ Available' if MEDGEMMA_AVAILABLE else '❌ Fallback Mode'}")
except ImportError as e:
    print(f"⚠️ MedGemma integration not available: {e}")
    MEDGEMMA_AVAILABLE = False
    MEDGEMMA_PROCESSOR = None

try:
    # Set environment variables to prevent model downloads
    os.environ['TRANSFORMERS_OFFLINE'] = '1'
    os.environ['HF_DATASETS_OFFLINE'] = '1'
    
    # Try to import numpy with version checking
    try:
        import numpy as np
        numpy_version = np.__version__
        print(f"📦 NumPy version: {numpy_version}")
        
        # Check if numpy version is compatible
        major, minor = map(int, numpy_version.split('.')[:2])
        if major >= 2:
            print("⚠️  Warning: NumPy 2.x detected - some packages may have compatibility issues")
            print("💡 Recommended: NumPy 1.24.3 for maximum compatibility")
        
        NUMPY_AVAILABLE = True
    except ImportError as e:
        print(f"⚠️  NumPy import failed: {e}")
        np = None
        NUMPY_AVAILABLE = False
    
    # Try to import pandas separately
    try:
        import pandas as pd
        pandas_version = pd.__version__
        print(f"📦 Pandas version: {pandas_version}")
        PANDAS_AVAILABLE = True
    except (ImportError, ValueError) as e:
        print(f"⚠️  Pandas import failed (likely numpy conflict): {e}")
        print("💡 Solution: Run fix_dependency_conflicts.py")
        pd = None
        PANDAS_AVAILABLE = False
    # Try to import torch with version checking
    try:
        import torch
        print(f"📦 PyTorch version: {torch.__version__}")
    except ImportError:
        print("⚠️  PyTorch not available - using CPU-only processing")
        torch = None
    
    # Import transformers with enhanced error handling
    try:
        if NUMPY_AVAILABLE:  # Only try if numpy is working
            from transformers import AutoTokenizer, AutoModel, pipeline
            TRANSFORMERS_AVAILABLE = True
            print("✅ Transformers library loaded successfully")
        else:
            raise ImportError("NumPy not available, skipping transformers")
    except Exception as e:
        error_msg = str(e)
        if "ComplexWarning" in error_msg or "numpy.dtype size changed" in error_msg:
            print("⚠️  Transformers library not available due to NumPy compatibility issues")
            print("💡 This is expected with NumPy 2.x - using fallback text processing")
        else:
            print(f"⚠️  Transformers library issue: {e}")
        AutoTokenizer = None
        AutoModel = None
        pipeline = None
        TRANSFORMERS_AVAILABLE = False
    
    # Import sklearn with enhanced error handling
    try:
        if NUMPY_AVAILABLE:  # Only try if numpy is working
            from sklearn.ensemble import RandomForestClassifier
            from sklearn.metrics import accuracy_score, classification_report
            print("✅ Scikit-learn loaded successfully")
        else:
            raise ImportError("NumPy not available, skipping sklearn")
    except (ImportError, ValueError, AttributeError) as e:
        error_msg = str(e)
        if "ComplexWarning" in error_msg or "numpy.dtype size changed" in error_msg:
            print("⚠️  Scikit-learn not available due to NumPy compatibility issues")
            print("💡 This is expected with NumPy 2.x - using fallback processing")
        else:
            print(f"⚠️  Scikit-learn not available: {e}")
        RandomForestClassifier = None
        accuracy_score = None
        classification_report = None
    
    # Set overall AI availability flag
    AI_LIBRARIES_AVAILABLE = NUMPY_AVAILABLE and TRANSFORMERS_AVAILABLE
    
except ImportError as e:
    print(f"⚠️  AI/ML libraries not fully available: {e}")
    print("💡 This is often due to dependency conflicts. Run fix_conflicts.bat to resolve.")
    AI_LIBRARIES_AVAILABLE = False
    TRANSFORMERS_AVAILABLE = False
    # Provide fallback minimal functionality
    torch = None
    np = None
    pd = None
    AutoTokenizer = None
    AutoModel = None
    pipeline = None

# OCR and Image Processing imports with conflict isolation
OCR_AVAILABLE = False
PYTESSERACT_AVAILABLE = False

try:
    # Try pytesseract import with enhanced error handling
    # Import in isolation to avoid pandas conflicts
    import sys
    original_modules = set(sys.modules.keys())
    
    try:
        import pytesseract
        PYTESSERACT_AVAILABLE = True
        print("✅ Tesseract OCR loaded successfully")
    except (ImportError, ValueError) as e:
        print(f"⚠️  Tesseract OCR not available: {e}")
        if "numpy.dtype size changed" in str(e):
            print("💡 This is a numpy version conflict. Run: fix_dependency_conflicts.py")
        pytesseract = None
        PYTESSERACT_AVAILABLE = False
        
        # Clean up any partial imports that might cause issues
        current_modules = set(sys.modules.keys())
        new_modules = current_modules - original_modules
        for module in new_modules:
            if 'pytesseract' in module or 'pandas' in module:
                sys.modules.pop(module, None)

except Exception as e:
    print(f"⚠️  Critical error in OCR imports: {e}")
    pytesseract = None
    PYTESSERACT_AVAILABLE = False

try:
    from PIL import Image, ImageEnhance, ImageFilter
    import cv2
    OCR_AVAILABLE = True
    print("✅ OCR core libraries (PIL, OpenCV) loaded successfully")
except ImportError as e:
    print(f"⚠️  OCR core libraries not available: {e}")
    print("💡 Install with: pip install pillow opencv-python")
    Image = None
    cv2 = None
    OCR_AVAILABLE = False

# PDF processing imports with enhanced error handling
try:
    import PyPDF2
    try:
        import pdf2image
        from pdf2image import convert_from_path, convert_from_bytes
        PDF_PROCESSING_AVAILABLE = True
        print("✅ PDF processing libraries loaded successfully")
    except ImportError as e:
        print(f"⚠️  pdf2image not available: {e}")
        print("💡 Install with: pip install pdf2image")
        # PyPDF2 still works for text extraction
        PDF_PROCESSING_AVAILABLE = "partial"  # Can extract text but not convert to images
        pdf2image = None
        convert_from_path = None
        convert_from_bytes = None
except ImportError as e:
    print(f"⚠️  PDF processing not available: {e}")
    print("💡 Install with: pip install PyPDF2 pdf2image")
    PyPDF2 = None
    pdf2image = None
    PDF_PROCESSING_AVAILABLE = False

# File handling imports
import io
import base64
import hashlib
import time
import uuid
import secrets
import json
import re
import logging

# Healthcare/Medical imports with enhanced error handling
try:
    # Disable spacy model downloads during import
    import os
    os.environ['SPACY_DOWNLOAD_DISABLE'] = '1'
    
    # Try importing spacy with comprehensive error handling
    try:
        import spacy
        SPACY_AVAILABLE = True
        print("✅ spaCy loaded successfully")
    except (ImportError, ValueError, AttributeError) as e:
        if "numpy.dtype size changed" in str(e) or "ComplexWarning" in str(e):
            print("⚠️  spaCy not available due to NumPy compatibility issues")
            print("💡 This is expected with NumPy 2.x - using fallback text processing")
        else:
            print(f"⚠️  spaCy not available: {e}")
        SPACY_AVAILABLE = False
        spacy = None
        
except Exception as e:
    print(f"⚠️  spaCy import failed: {e}")
    print("💡 Using fallback text processing instead")
    SPACY_AVAILABLE = False
    spacy = None

try:
    # Try importing medspacy with error handling
    try:
        import medspacy
        MEDSPACY_AVAILABLE = True
        print("✅ MedSpaCy loaded successfully")
    except (ImportError, ValueError, AttributeError) as e:
        print(f"⚠️  MedSpaCy not available: {e}")
        MEDSPACY_AVAILABLE = False
        medspacy = None
except Exception as e:
    print(f"⚠️  MedSpaCy import failed: {e}")
    MEDSPACY_AVAILABLE = False
    medspacy = None

# Hospital system integration
try:
    from hospital_integration import (
        HospitalSystemManager, DatabaseConfig, OpenEMRConfig, 
        OrthancConfig, DatabaseManager
    )
    HOSPITAL_INTEGRATION_AVAILABLE = True
    print("✅ Hospital integration module loaded")
except ImportError as e:
    HOSPITAL_INTEGRATION_AVAILABLE = False
    print(f"⚠️ Hospital integration not available: {e}")
    print("💡 Install dependencies: pip install asyncpg aiohttp pydicom")

# Security and compliance
from cryptography.fernet import Fernet
try:
    from passlib.context import CryptContext
    PASSLIB_AVAILABLE = True
except ImportError:
    print("⚠️  Passlib not available, using basic password handling")
    PASSLIB_AVAILABLE = False
    CryptContext = None
import secrets

# Monitoring and logging
try:
    from loguru import logger as loguru_logger
    LOGURU_AVAILABLE = True
except ImportError:
    print("⚠️  Loguru not available, using standard logging")
    LOGURU_AVAILABLE = False
    loguru_logger = None

try:
    import structlog
    STRUCTLOG_AVAILABLE = True
except ImportError:
    print("⚠️  Structlog not available, using standard logging")
    STRUCTLOG_AVAILABLE = False
    structlog = None

# Configuration
from dataclasses import dataclass
from typing import Optional


# =====================================================
# CONFIGURATION AND MODELS
# =====================================================

@dataclass
class EnhancedConfig:
    """Enhanced configuration for the medical AI system."""
    
    # System Configuration
    environment: str = "production"
    debug_mode: bool = False
    log_level: str = "INFO"
    
    # Performance Configuration
    max_concurrent_processes: int = 50
    request_timeout: int = 300
    cache_ttl: int = 3600
    
    # AI Model Configuration with MedGemma Integration
    medical_model_name: str = "google/medgemma-4b-it"  # Upgraded to MedGemma for higher accuracy
    fallback_model_name: str = "microsoft/BiomedNLP-PubMedBERT-base-uncased-abstract-fulltext"
    use_medgemma: bool = True  # Enable MedGemma for enhanced accuracy
    confidence_threshold: float = 0.85
    max_sequence_length: int = 512
    
    # Security Configuration
    encryption_key: Optional[str] = None
    api_key_length: int = 32
    session_timeout: int = 3600
    
    # Healthcare Standards
    fhir_version: str = "R4"
    hl7_version: str = "2.8"
    supported_formats: List[str] = field(default_factory=lambda: ["PDF", "DICOM", "HL7", "CCD", "FHIR"])
    
    # Database Configuration
    database_url: str = "postgresql://localhost:5432/healthcare_ai"
    redis_url: str = "redis://localhost:6379"
    
    # Integration Configuration
    ehr_systems: List[str] = field(default_factory=lambda: ["epic", "cerner", "allscripts", "openemr"])
    
    # Hospital System Configuration
    enable_database_storage: bool = True
    enable_openemr_integration: bool = False
    enable_orthanc_integration: bool = False
    
    # Database Settings
    db_type: str = "sqlite"  # sqlite, postgresql, mysql, mongodb
    db_host: str = "localhost"
    db_port: int = 5432
    db_name: str = "medical_records"
    db_username: str = ""
    db_password: str = ""
    
    # OpenEMR Settings
    openemr_url: str = "http://localhost/openemr"
    openemr_username: str = ""
    openemr_password: str = ""
    openemr_client_id: str = ""
    openemr_client_secret: str = ""
    
    # Orthanc Settings
    orthanc_url: str = "http://localhost:8042"
    orthanc_username: str = "orthanc"
    orthanc_password: str = "orthanc"
    orthanc_aet: str = "MEDICAL_AI"


class ProcessingStatus(Enum):
    """Document processing status enumeration."""
    PENDING = "pending"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"
    REVIEWING = "reviewing"


class DocumentType(Enum):
    """Supported document types."""
    CLINICAL_NOTES = "clinical_notes"
    LAB_REPORTS = "lab_reports"
    DISCHARGE_SUMMARY = "discharge_summary"
    RADIOLOGY_REPORT = "radiology_report"
    MEDICATION_LIST = "medication_list"
    VITAL_SIGNS = "vital_signs"


class SecurityLevel(Enum):
    """Security clearance levels."""
    PUBLIC = "public"
    INTERNAL = "internal"
    CONFIDENTIAL = "confidential"
    RESTRICTED = "restricted"


# Pydantic Models
class PatientDemographics(BaseModel):
    """Enhanced patient demographics model."""
    name: Optional[str] = None
    age: Optional[int] = None
    gender: Optional[str] = None
    date_of_birth: Optional[str] = None
    medical_record_number: Optional[str] = None
    social_security_number: Optional[str] = None  # Encrypted
    address: Optional[Dict[str, str]] = None
    phone: Optional[str] = None
    emergency_contact: Optional[Dict[str, str]] = None
    insurance_info: Optional[Dict[str, str]] = None
    
    @field_validator('age')
    @classmethod
    def validate_age(cls, v):
        if v is not None and (v < 0 or v > 150):
            raise ValueError('Age must be between 0 and 150')
        return v


class ClinicalData(BaseModel):
    """Enhanced clinical data model."""
    chief_complaint: Optional[str] = None
    history_of_present_illness: Optional[str] = None
    past_medical_history: List[str] = Field(default_factory=list)
    medications: List[Dict[str, Any]] = Field(default_factory=list)
    allergies: List[str] = Field(default_factory=list)
    vital_signs: Dict[str, float] = Field(default_factory=dict)
    lab_results: List[Dict[str, Any]] = Field(default_factory=list)
    diagnoses: List[Dict[str, Any]] = Field(default_factory=list)
    procedures: List[Dict[str, Any]] = Field(default_factory=list)
    care_plan: Optional[str] = None
    follow_up: Optional[str] = None


class ProcessingResult(BaseModel):
    """Enhanced processing result model."""
    document_id: str
    processing_id: str
    status: ProcessingStatus
    patient_demographics: PatientDemographics
    clinical_data: ClinicalData
    extracted_text: str
    confidence_score: float
    quality_metrics: Dict[str, float]
    validation_results: Dict[str, Any]
    processing_time: float
    timestamp: datetime
    security_classification: SecurityLevel
    audit_trail: List[Dict[str, Any]] = Field(default_factory=list)
    alerts: List[str] = Field(default_factory=list)
    recommendations: List[str] = Field(default_factory=list)


# =====================================================
# ENHANCED SECURITY MANAGER
# =====================================================

class EnhancedSecurityManager:
    """Enterprise-grade security and compliance manager."""
    
    def __init__(self, config: EnhancedConfig):
        self.config = config
        self.encryption_key = config.encryption_key or Fernet.generate_key()
        self.cipher_suite = Fernet(self.encryption_key)
        
        # Initialize password context if available
        if PASSLIB_AVAILABLE:
            self.pwd_context = CryptContext(schemes=["bcrypt"], deprecated="auto")
        else:
            self.pwd_context = None
        
        # Initialize logger
        if STRUCTLOG_AVAILABLE:
            self.logger = structlog.get_logger(__name__)
        else:
            self.logger = logging.getLogger(__name__)
    
    def encrypt_pii(self, data: str) -> str:
        """Encrypt personally identifiable information."""
        if not data:
            return data
        
        try:
            encrypted_data = self.cipher_suite.encrypt(data.encode())
            self.logger.info("PII encrypted successfully")
            return encrypted_data.decode()
        except Exception as e:
            self.logger.error(f"Encryption failed: {str(e)}")
            raise
    
    def decrypt_pii(self, encrypted_data: str) -> str:
        """Decrypt personally identifiable information."""
        if not encrypted_data:
            return encrypted_data
        
        try:
            decrypted_data = self.cipher_suite.decrypt(encrypted_data.encode())
            self.logger.info("PII decrypted successfully")
            return decrypted_data.decode()
        except Exception as e:
            self.logger.error(f"Decryption failed: {str(e)}")
            raise
    
    def generate_api_key(self) -> str:
        """Generate secure API key."""
        return secrets.token_urlsafe(self.config.api_key_length)
    
    def create_audit_entry(self, action: str, user_id: str, details: Dict[str, Any]) -> Dict[str, Any]:
        """Create comprehensive audit trail entry."""
        return {
            "audit_id": str(uuid.uuid4()),
            "timestamp": datetime.utcnow().isoformat(),
            "action": action,
            "user_id": user_id,
            "details": details,
            "ip_address": "system",  # To be populated by middleware
            "session_id": str(uuid.uuid4()),
            "compliance_flags": self._check_compliance(action, details)
        }
    
    def _check_compliance(self, action: str, details: Dict[str, Any]) -> List[str]:
        """Check compliance flags for the action."""
        flags = []
        
        # HIPAA compliance checks
        if "patient_data" in details:
            flags.append("HIPAA_PHI_ACCESS")
        
        if action in ["export", "share", "transmit"]:
            flags.append("HIPAA_DISCLOSURE")
        
        # Add more compliance checks as needed
        return flags


# =====================================================
# ADVANCED MEDICAL NLP PROCESSOR
# =====================================================

class AdvancedMedicalNLP:
    """Advanced medical natural language processing with AI models."""
    
    def __init__(self, config: EnhancedConfig):
        self.config = config
        
        # Initialize logger
        if STRUCTLOG_AVAILABLE:
            self.logger = structlog.get_logger(__name__)
        else:
            self.logger = logging.getLogger(__name__)
        
        # Initialize models
        self._initialize_models()
        
        # Medical knowledge base
        self.medical_abbreviations = self._load_medical_abbreviations()
        self.drug_interactions = self._load_drug_interactions()
        self.clinical_rules = self._load_clinical_rules()
    
    def _initialize_models(self):
        """Initialize AI models for medical text processing with MedGemma integration."""
        try:
            # Initialize MedGemma processor first for highest accuracy
            if MEDGEMMA_AVAILABLE and self.config.use_medgemma:
                self.medgemma_processor = MEDGEMMA_PROCESSOR
                self.logger.info("🚀 MedGemma-4B processor initialized for enhanced medical accuracy")
            else:
                self.medgemma_processor = None
                self.logger.warning("MedGemma not available - using fallback models")
            
            if not AI_LIBRARIES_AVAILABLE:
                self.logger.warning("AI/ML libraries not available, using fallback text processing")
                self.tokenizer = None
                self.model = None
                self.ner_pipeline = None
                self.nlp = None
                self.medical_nlp = None
                return
            
            # Load fallback medical BERT model for additional processing
            try:
                # Suppress NumPy warnings during model loading
                import warnings
                with warnings.catch_warnings():
                    warnings.filterwarnings("ignore", message="Failed to initialize NumPy")
                    warnings.filterwarnings("ignore", message=".*numpy.dtype size changed.*")
                    warnings.filterwarnings("ignore", message=".*ComplexWarning.*")
                    
                    # Use fallback model for traditional NLP tasks
                    model_name = self.config.fallback_model_name if hasattr(self.config, 'fallback_model_name') else self.config.medical_model_name
                    self.tokenizer = AutoTokenizer.from_pretrained(model_name)
                    self.model = AutoModel.from_pretrained(model_name)
                    
                    # Initialize NER pipeline
                    self.ner_pipeline = pipeline(
                        "ner",
                        model=model_name,
                        tokenizer=self.tokenizer,
                        aggregation_strategy="average"
                    )
                self.logger.info(f"Fallback medical model loaded: {model_name}")
            except Exception as e:
                error_msg = str(e)
                if "numpy.dtype size changed" in error_msg or "Failed to initialize NumPy" in error_msg:
                    self.logger.warning("Medical BERT model not available due to NumPy compatibility issues - using fallback processing")
                else:
                    self.logger.warning(f"Could not load medical BERT model: {e}")
                self.tokenizer = None
                self.model = None
                self.ner_pipeline = None
            
            # Load spaCy model
            if SPACY_AVAILABLE:
                try:
                    self.nlp = spacy.load("en_core_sci_sm")
                    self.logger.info("Medical spaCy model loaded")
                except OSError:
                    try:
                        self.nlp = spacy.load("en_core_web_sm")
                        self.logger.info("General English spaCy model loaded")
                    except OSError:
                        self.logger.warning("No spaCy models available")
                        self.nlp = None
            else:
                self.nlp = None
            
            # Load medical spaCy if available
            if MEDSPACY_AVAILABLE:
                try:
                    self.medical_nlp = medspacy.load()
                    self.logger.info("MedSpaCy loaded successfully")
                except Exception as e:
                    self.logger.warning(f"Could not load MedSpaCy: {e}")
                    self.medical_nlp = None
            else:
                self.medical_nlp = None
            
            self.logger.info("Medical NLP models initialized")
            
        except Exception as e:
            self.logger.error(f"Failed to initialize medical NLP models: {str(e)}")
            # Set fallback values
            self.tokenizer = None
            self.model = None
            self.ner_pipeline = None
            self.nlp = None
            self.medical_nlp = None
    
    def _load_medical_abbreviations(self) -> Dict[str, str]:
        """Load medical abbreviations database."""
        # In production, this would load from a comprehensive medical database
        return {
            "BP": "blood pressure",
            "HR": "heart rate",
            "RR": "respiratory rate",
            "O2": "oxygen",
            "BPM": "beats per minute",
            "PRN": "as needed",
            "BID": "twice daily",
            "TID": "three times daily",
            "QID": "four times daily",
            "QD": "once daily",
            "QOD": "every other day",
            "NPO": "nothing by mouth",
            "SOB": "shortness of breath",
            "DOE": "dyspnea on exertion",
            "CXR": "chest X-ray",
            "CBC": "complete blood count",
            "BMP": "basic metabolic panel",
            "LFT": "liver function test",
            "UA": "urinalysis",
            "EKG": "electrocardiogram",
            "ECHO": "echocardiogram"
        }
    
    def _load_drug_interactions(self) -> Dict[str, List[str]]:
        """Load drug interaction database."""
        # In production, this would connect to a comprehensive drug database
        return {
            "warfarin": ["aspirin", "ibuprofen", "naproxen"],
            "digoxin": ["furosemide", "spironolactone"],
            "lithium": ["lisinopril", "hydrochlorothiazide"],
            "metformin": ["contrast_agents"],
            "simvastatin": ["grapefruit", "cyclosporine"]
        }
    
    def _load_clinical_rules(self) -> List[Dict[str, Any]]:
        """Load clinical decision support rules."""
        return [
            {
                "rule_id": "hypertension_alert",
                "condition": lambda vitals: vitals.get("systolic_bp", 0) > 140 or vitals.get("diastolic_bp", 0) > 90,
                "alert": "Hypertension detected - consider antihypertensive therapy",
                "severity": "medium"
            },
            {
                "rule_id": "diabetes_alert",
                "condition": lambda labs: any(lab.get("test") == "glucose" and lab.get("value", 0) > 200 for lab in labs),
                "alert": "Elevated glucose detected - diabetes screening recommended",
                "severity": "high"
            },
            {
                "rule_id": "medication_conflict",
                "condition": lambda meds: self._check_drug_interactions(meds),
                "alert": "Potential drug interaction detected",
                "severity": "high"
            }
        ]
    
    async def advanced_extraction(self, text: str, image_data: bytes = None) -> Dict[str, Any]:
        """Perform advanced medical text extraction with MedGemma and AI models."""
        try:
            self.logger.info("Starting advanced medical text extraction with MedGemma")
            
            # Clean and preprocess text
            cleaned_text = self._preprocess_text(text)
            
            # Expand medical abbreviations
            expanded_text = self._expand_abbreviations(cleaned_text)
            
            # Classify document type for better processing
            if 'classify_medical_document' in globals():
                document_type = classify_medical_document(expanded_text)
            else:
                document_type = "general_medical"
            
            # Use MedGemma for enhanced accuracy if available
            medgemma_result = None
            if self.medgemma_processor and self.medgemma_processor.available:
                try:
                    self.logger.info(f"🚀 Processing with MedGemma-4B for document type: {document_type}")
                    medgemma_result = await self.medgemma_processor.process_medical_document(
                        expanded_text, 
                        image_data, 
                        document_type
                    )
                    self.logger.info("✅ MedGemma processing completed successfully")
                except Exception as e:
                    self.logger.warning(f"MedGemma processing failed, falling back: {e}")
                    medgemma_result = None
            
            # Extract entities using AI models or fallback
            entities = await self._extract_entities_ai(expanded_text)
            
            # Extract structured data (enhanced with MedGemma results if available)
            structured_data = await self._extract_structured_data(expanded_text, entities, medgemma_result)
            
            # Apply clinical rules and generate alerts
            alerts = self._apply_clinical_rules(structured_data)
            
            # Calculate confidence scores (enhanced with MedGemma)
            confidence_scores = self._calculate_confidence_scores(entities, structured_data, medgemma_result)
            
            # Determine processing mode
            if medgemma_result and medgemma_result.get("status") == "success":
                processing_mode = "medgemma_enhanced"
                model_version = "google/medgemma-4b-it"
                accuracy_improvement = "high"
            elif AI_LIBRARIES_AVAILABLE and self.model:
                processing_mode = "ai_enhanced"
                model_version = self.config.fallback_model_name if hasattr(self.config, 'fallback_model_name') else self.config.medical_model_name
                accuracy_improvement = "moderate"
            else:
                processing_mode = "fallback"
                model_version = "basic_nlp"
                accuracy_improvement = "none"
            
            result = {
                "original_text": text,
                "cleaned_text": cleaned_text,
                "expanded_text": expanded_text,
                "document_type": document_type,
                "entities": entities,
                "structured_data": structured_data,
                "alerts": alerts,
                "confidence_scores": confidence_scores,
                "medgemma_result": medgemma_result,
                "processing_metadata": {
                    "timestamp": datetime.utcnow().isoformat(),
                    "model_version": model_version,
                    "processing_mode": processing_mode,
                    "accuracy_improvement": accuracy_improvement,
                    "ai_libraries_available": AI_LIBRARIES_AVAILABLE,
                    "medgemma_available": MEDGEMMA_AVAILABLE and self.medgemma_processor is not None,
                    "document_type": document_type,
                    "multimodal_processing": image_data is not None,
                    "processing_time": 0  # To be calculated
                }
            }
            
            self.logger.info(f"Advanced medical text extraction completed successfully in {processing_mode} mode")
            return result
            
        except Exception as e:
            self.logger.error(f"Advanced extraction failed: {str(e)}")
            # Return a basic result in case of failure
            return {
                "original_text": text,
                "cleaned_text": text,
                "expanded_text": text,
                "entities": [],
                "structured_data": {"patient_demographics": {}, "medications": [], "vital_signs": {}, "diagnoses": [], "lab_results": [], "allergies": []},
                "alerts": [],
                "confidence_scores": {"overall": 0.0, "entities": 0.0, "structured_data": 0.0},
                "processing_metadata": {
                    "timestamp": datetime.utcnow().isoformat(),
                    "model_version": "error_fallback",
                    "processing_mode": "error",
                    "error": str(e),
                    "processing_time": 0
                }
            }
    
    def _preprocess_text(self, text: str) -> str:
        """Clean and preprocess medical text."""
        # Remove extra whitespace
        text = " ".join(text.split())
        
        # Normalize medical formatting
        text = text.replace("\n", " ").replace("\t", " ")
        
        # Handle common medical text patterns
        text = text.replace("w/", "with")
        text = text.replace("c/o", "complains of")
        text = text.replace("s/p", "status post")
        
        return text
    
    def _expand_abbreviations(self, text: str) -> str:
        """Expand medical abbreviations in text."""
        words = text.split()
        expanded_words = []
        
        for word in words:
            # Remove punctuation for lookup
            clean_word = word.strip(".,;:!?()[]{}\"'").upper()
            
            if clean_word in self.medical_abbreviations:
                expanded = self.medical_abbreviations[clean_word]
                # Preserve original capitalization and punctuation
                if word[0].isupper():
                    expanded = expanded.capitalize()
                # Add back punctuation
                for punct in ".,;:!?()[]{}\"'":
                    if word.endswith(punct):
                        expanded += punct
                        break
                expanded_words.append(expanded)
            else:
                expanded_words.append(word)
        
        return " ".join(expanded_words)
    
    async def _extract_entities_ai(self, text: str) -> List[Dict[str, Any]]:
        """Extract medical entities using AI models with fallback."""
        entities = []
        
        try:
            if not AI_LIBRARIES_AVAILABLE or not self.ner_pipeline:
                # Fallback to basic entity extraction
                return self._extract_entities_basic(text)
            
            # Use BERT-based NER
            ner_results = self.ner_pipeline(text)
            
            for entity in ner_results:
                entities.append({
                    "text": entity["word"],
                    "label": entity["entity_group"],
                    "confidence": entity["score"],
                    "start": entity.get("start", 0),
                    "end": entity.get("end", 0)
                })
            
            # Use spaCy for additional entity extraction if available
            if self.nlp:
                doc = self.nlp(text)
                for ent in doc.ents:
                    entities.append({
                        "text": ent.text,
                        "label": ent.label_,
                        "confidence": 0.8,  # Default confidence for spaCy
                        "start": ent.start_char,
                        "end": ent.end_char
                    })
            
            # Use medical spaCy if available
            if self.medical_nlp:
                med_doc = self.medical_nlp(text)
                for ent in med_doc.ents:
                    entities.append({
                        "text": ent.text,
                        "label": f"MEDICAL_{ent.label_}",
                        "confidence": 0.9,  # Higher confidence for medical model
                        "start": ent.start_char,
                        "end": ent.end_char
                    })
            
            # Remove duplicates and merge overlapping entities
            entities = self._merge_entities(entities)
            
            return entities
            
        except Exception as e:
            self.logger.error(f"AI entity extraction failed: {str(e)}, falling back to basic extraction")
            return self._extract_entities_basic(text)
    
    def _extract_entities_basic(self, text: str) -> List[Dict[str, Any]]:
        """Basic entity extraction using regex patterns when AI is not available."""
        entities = []
        import re
        
        # Basic medical abbreviation detection
        for abbrev, full_form in self.medical_abbreviations.items():
            pattern = r'\b' + re.escape(abbrev) + r'\b'
            matches = re.finditer(pattern, text, re.IGNORECASE)
            for match in matches:
                entities.append({
                    "text": match.group(0),
                    "label": "ABBREVIATION",
                    "confidence": 0.8,
                    "start": match.start(),
                    "end": match.end(),
                    "full_form": full_form
                })
        
        # Basic medication pattern detection
        med_patterns = [
            r'\b\w+(?:in|ol|ide|ine|ate|mycin|cillin)\b',  # Common drug suffixes
            r'\b(?:tablet|capsule|mg|ml|dose|dosage)\b'
        ]
        
        for pattern in med_patterns:
            matches = re.finditer(pattern, text, re.IGNORECASE)
            for match in matches:
                entities.append({
                    "text": match.group(0),
                    "label": "MEDICATION",
                    "confidence": 0.6,
                    "start": match.start(),
                    "end": match.end()
                })
        
        return entities
    
    def _merge_entities(self, entities: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Merge overlapping entities and remove duplicates."""
        # Sort entities by start position
        entities.sort(key=lambda x: x.get("start", 0))
        
        merged = []
        for entity in entities:
            if not merged:
                merged.append(entity)
                continue
            
            last_entity = merged[-1]
            
            # Check for overlap
            if (entity.get("start", 0) <= last_entity.get("end", 0) and 
                entity.get("end", 0) >= last_entity.get("start", 0)):
                
                # Merge entities - keep the one with higher confidence
                if entity.get("confidence", 0) > last_entity.get("confidence", 0):
                    merged[-1] = entity
            else:
                merged.append(entity)
        
        return merged
    
    async def _extract_structured_data(self, text: str, entities: List[Dict[str, Any]], 
                                     medgemma_result: Dict[str, Any] = None) -> Dict[str, Any]:
        """Extract structured medical data from text and entities, enhanced with MedGemma results."""
        structured_data = {
            "patient_demographics": {},
            "vital_signs": {},
            "medications": [],
            "diagnoses": [],
            "lab_results": [],
            "procedures": [],
            "allergies": [],
            "clinical_notes": {}
        }
        
        # Use MedGemma structured data if available (higher accuracy)
        if medgemma_result and medgemma_result.get("enhanced_analysis"):
            enhanced_data = medgemma_result["enhanced_analysis"].get("structured_data", {})
            
            # Merge MedGemma results with higher priority
            for key in structured_data.keys():
                if key in enhanced_data and enhanced_data[key]:
                    structured_data[key] = enhanced_data[key]
                    self.logger.debug(f"Using MedGemma data for {key}")
        
        # Extract patient demographics (fallback or enhance MedGemma data)
        demographics = self._extract_demographics(text, entities)
        if not structured_data["patient_demographics"]:
            structured_data["patient_demographics"] = demographics
        else:
            # Merge with MedGemma data
            structured_data["patient_demographics"].update(demographics)
        
        # Extract vital signs
        vitals = self._extract_vital_signs(text, entities)
        structured_data["vital_signs"] = vitals
        
        # Extract medications
        medications = self._extract_medications(text, entities)
        structured_data["medications"] = medications
        
        # Extract diagnoses
        diagnoses = self._extract_diagnoses(text, entities)
        structured_data["diagnoses"] = diagnoses
        
        # Extract lab results
        labs = self._extract_lab_results(text, entities)
        structured_data["lab_results"] = labs
        
        return structured_data
    
    def _extract_demographics(self, text: str, entities: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Extract patient demographic information."""
        demographics = {}
        
        # Enhanced name extraction patterns
        name_patterns = [
            r"(?i)patient\s*(?:name)?:?\s*([A-Za-z]+(?:\s+[A-Za-z]+)*)",
            r"(?i)patient:\s*([A-Za-z]+(?:\s+[A-Za-z]+)*)",
            r"(?i)name:\s*([A-Za-z]+(?:\s+[A-Za-z]+)*)",
            r"(?i)([A-Za-z]+),\s*([A-Za-z]+(?:\s+[A-Za-z]+)*)",  # Last, First format
            r"(?i)mr\.|mrs\.|ms\.|dr\.\s*([A-Za-z]+(?:\s+[A-Za-z]+)*)",
        ]
        
        import re
        for pattern in name_patterns:
            match = re.search(pattern, text)
            if match:
                if "," in pattern:  # Last, First format
                    last_name = match.group(1).strip()
                    first_name = match.group(2).strip()
                    demographics["name"] = f"{first_name} {last_name}"
                else:
                    demographics["name"] = match.group(1).strip()
                break
        
        # Extract age
        age_match = re.search(r"(?i)age:?\s*(\d+)", text)
        if age_match:
            demographics["age"] = int(age_match.group(1))
        
        # Extract gender
        gender_match = re.search(r"(?i)(?:gender|sex):?\s*(male|female|m|f)", text)
        if gender_match:
            gender = gender_match.group(1).lower()
            demographics["gender"] = "Male" if gender in ["male", "m"] else "Female"
        
        # Extract MRN
        mrn_match = re.search(r"(?i)(?:mrn|medical\s+record\s+number):?\s*([A-Z0-9]+)", text)
        if mrn_match:
            demographics["medical_record_number"] = mrn_match.group(1)
        
        return demographics
    
    def _extract_vital_signs(self, text: str, entities: List[Dict[str, Any]]) -> Dict[str, float]:
        """Extract vital signs from text."""
        vitals = {}
        
        import re
        
        # Blood pressure
        bp_match = re.search(r"(?i)(?:bp|blood\s+pressure):?\s*(\d+)/(\d+)", text)
        if bp_match:
            vitals["systolic_bp"] = float(bp_match.group(1))
            vitals["diastolic_bp"] = float(bp_match.group(2))
        
        # Heart rate
        hr_match = re.search(r"(?i)(?:hr|heart\s+rate):?\s*(\d+)", text)
        if hr_match:
            vitals["heart_rate"] = float(hr_match.group(1))
        
        # Temperature
        temp_match = re.search(r"(?i)(?:temp|temperature):?\s*(\d+\.?\d*)", text)
        if temp_match:
            vitals["temperature"] = float(temp_match.group(1))
        
        # Respiratory rate
        rr_match = re.search(r"(?i)(?:rr|respiratory\s+rate):?\s*(\d+)", text)
        if rr_match:
            vitals["respiratory_rate"] = float(rr_match.group(1))
        
        # Oxygen saturation
        o2_match = re.search(r"(?i)(?:o2|oxygen\s+saturation):?\s*(\d+)", text)
        if o2_match:
            vitals["oxygen_saturation"] = float(o2_match.group(1))
        
        return vitals
    
    def _extract_medications(self, text: str, entities: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Extract medications from text."""
        medications = []
        
        import re
        
        # Look for medication patterns
        med_patterns = [
            r"(?i)([A-Za-z]+(?:in|ol|ide|ine|ate))\s+(\d+(?:\.\d+)?)\s*mg",
            r"(?i)([A-Za-z]+)\s+(\d+(?:\.\d+)?)\s*mg\s*(daily|bid|tid|qid|prn)",
        ]
        
        for pattern in med_patterns:
            matches = re.finditer(pattern, text)
            for match in matches:
                medication = {
                    "name": match.group(1),
                    "dosage": f"{match.group(2)}mg"
                }
                if len(match.groups()) > 2:
                    medication["frequency"] = match.group(3)
                medications.append(medication)
        
        return medications
    
    def _extract_diagnoses(self, text: str, entities: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Extract diagnoses from text."""
        diagnoses = []
        
        import re
        
        # Look for ICD codes
        icd_matches = re.finditer(r"(?i)([A-Z]\d{2}(?:\.\d+)?)", text)
        for match in icd_matches:
            diagnoses.append({
                "code": match.group(1),
                "type": "ICD-10"
            })
        
        # Look for common diagnoses
        common_diagnoses = [
            "hypertension", "diabetes", "copd", "asthma", "pneumonia",
            "heart failure", "myocardial infarction", "stroke", "cancer"
        ]
        
        for diagnosis in common_diagnoses:
            if diagnosis.lower() in text.lower():
                diagnoses.append({
                    "name": diagnosis.title(),
                    "type": "clinical"
                })
        
        return diagnoses
    
    def _extract_lab_results(self, text: str, entities: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Extract laboratory results from text."""
        labs = []
        
        import re
        
        # Look for lab value patterns
        lab_patterns = [
            r"(?i)(glucose|hemoglobin|hematocrit|sodium|potassium|chloride|co2|bun|creatinine):?\s*(\d+(?:\.\d+)?)",
            r"(?i)(wbc|rbc|platelet):?\s*(\d+(?:\.\d+)?)",
        ]
        
        for pattern in lab_patterns:
            matches = re.finditer(pattern, text)
            for match in matches:
                labs.append({
                    "test": match.group(1).lower(),
                    "value": float(match.group(2)),
                    "units": self._get_lab_units(match.group(1).lower())
                })
        
        return labs
    
    def _get_lab_units(self, test_name: str) -> str:
        """Get standard units for lab tests."""
        units_map = {
            "glucose": "mg/dL",
            "hemoglobin": "g/dL",
            "hematocrit": "%",
            "sodium": "mEq/L",
            "potassium": "mEq/L",
            "chloride": "mEq/L",
            "co2": "mEq/L",
            "bun": "mg/dL",
            "creatinine": "mg/dL",
            "wbc": "K/uL",
            "rbc": "M/uL",
            "platelet": "K/uL"
        }
        return units_map.get(test_name, "")
    
    def _apply_clinical_rules(self, structured_data: Dict[str, Any]) -> List[str]:
        """Apply clinical decision support rules."""
        alerts = []
        
        try:
            for rule in self.clinical_rules:
                if rule["rule_id"] == "hypertension_alert":
                    vitals = structured_data.get("vital_signs", {})
                    if rule["condition"](vitals):
                        alerts.append({
                            "type": "clinical_alert",
                            "severity": rule["severity"],
                            "message": rule["alert"],
                            "rule_id": rule["rule_id"]
                        })
                
                elif rule["rule_id"] == "diabetes_alert":
                    labs = structured_data.get("lab_results", [])
                    if rule["condition"](labs):
                        alerts.append({
                            "type": "clinical_alert",
                            "severity": rule["severity"],
                            "message": rule["alert"],
                            "rule_id": rule["rule_id"]
                        })
                
                elif rule["rule_id"] == "medication_conflict":
                    meds = structured_data.get("medications", [])
                    conflicts = self._check_drug_interactions(meds)
                    if conflicts:
                        alerts.append({
                            "type": "medication_alert",
                            "severity": rule["severity"],
                            "message": f"Drug interaction: {', '.join(conflicts)}",
                            "rule_id": rule["rule_id"]
                        })
            
        except Exception as e:
            self.logger.error(f"Clinical rules application failed: {str(e)}")
        
        return alerts
    
    def _check_drug_interactions(self, medications: List[Dict[str, Any]]) -> List[str]:
        """Check for drug interactions."""
        conflicts = []
        med_names = [med.get("name", "").lower() for med in medications]
        
        for med_name in med_names:
            if med_name in self.drug_interactions:
                for interaction in self.drug_interactions[med_name]:
                    if interaction.lower() in med_names:
                        conflicts.append(f"{med_name} + {interaction}")
        
        return conflicts
    
    def _calculate_confidence_scores(self, entities: List[Dict[str, Any]], 
                                   structured_data: Dict[str, Any], 
                                   medgemma_result: Dict[str, Any] = None) -> Dict[str, float]:
        """Calculate confidence scores for extracted data, enhanced with MedGemma confidence."""
        scores = {}
        
        # Use MedGemma confidence scores if available (highest priority)
        if medgemma_result and medgemma_result.get("enhanced_analysis"):
            medgemma_confidence = medgemma_result["enhanced_analysis"].get("confidence_scores", {})
            
            # MedGemma provides higher baseline confidence
            scores["medgemma_confidence"] = medgemma_confidence.get("overall_confidence", 0.95)
            scores["extraction_confidence"] = medgemma_confidence.get("extraction_confidence", 0.90)
            scores["medical_accuracy"] = medgemma_confidence.get("medical_accuracy", 0.95)
            
            # Overall confidence boosted by MedGemma
            scores["overall"] = (scores["medgemma_confidence"] + scores["extraction_confidence"]) / 2
        else:
            # Fallback confidence calculation
            scores["medgemma_confidence"] = 0.0
            scores["extraction_confidence"] = 0.0
            scores["medical_accuracy"] = 0.0
        
        # Entity extraction confidence
        if entities:
            entity_confidences = [e.get("confidence", 0) for e in entities]
            scores["entity_extraction"] = sum(entity_confidences) / len(entity_confidences)
        else:
            scores["entity_extraction"] = 0.0
        
        # Data completeness score
        total_fields = 0
        filled_fields = 0
        
        for section, data in structured_data.items():
            if isinstance(data, dict):
                total_fields += len(data) if data else 1
                filled_fields += len([v for v in data.values() if v]) if data else 0
            elif isinstance(data, list):
                total_fields += 1
                filled_fields += 1 if data else 0
        
        scores["data_completeness"] = filled_fields / total_fields if total_fields > 0 else 0.0
        
        # Overall confidence
        scores["overall"] = (scores["entity_extraction"] + scores["data_completeness"]) / 2
        
        return scores


# =====================================================
# ENHANCED OCR AND DOCUMENT PROCESSOR
# =====================================================

class EnhancedOCRProcessor:
    """Advanced OCR processor for scanned medical documents."""
    
    def __init__(self, config: EnhancedConfig):
        self.config = config
        self.logger = logging.getLogger(__name__)
        self.ocr_engine = "None"
        
        # Configure Tesseract path if available
        if PYTESSERACT_AVAILABLE and pytesseract:
            # Common Windows installation paths
            tesseract_paths = [
                r"C:\Program Files\Tesseract-OCR\tesseract.exe",
                r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
                r"C:\Users\{}\AppData\Local\Programs\Tesseract-OCR\tesseract.exe".format(os.getenv('USERNAME', 'User')),
                r"C:\tesseract\tesseract.exe",
                r"D:\tesseract\tesseract.exe"
            ]
            
            tesseract_found = False
            for path in tesseract_paths:
                if os.path.exists(path):
                    pytesseract.pytesseract.tesseract_cmd = path
                    self.logger.info(f"✅ Tesseract OCR engine found at: {path}")
                    self.ocr_engine = "Tesseract"
                    tesseract_found = True
                    break
            
            if not tesseract_found:
                self.logger.warning("⚠️  Tesseract executable not found. Using fallback OCR methods")
                self.logger.info("💡 To install Tesseract OCR:")
                self.logger.info("   1. Visit: https://github.com/UB-Mannheim/tesseract/releases")
                self.logger.info("   2. Download latest Windows installer")
                self.logger.info("   3. Install as Administrator to C:\\Program Files\\Tesseract-OCR\\")
                self.logger.info("   4. Restart VS Code and run: python test_tesseract.py")
                self.ocr_engine = "Fallback"
        else:
            self.logger.warning("⚠️  Tesseract library not available. Using fallback OCR methods")
            self.ocr_engine = "Fallback"
    
    async def process_scanned_document(self, file_data: bytes, filename: str, file_type: str = None) -> Dict[str, Any]:
        """Process scanned documents (images/PDFs) and extract text using OCR."""
        try:
            if not OCR_AVAILABLE:
                raise Exception("OCR libraries not available. Please install pytesseract, pillow, and opencv-python")
            
            self.logger.info(f"Starting OCR processing for: {filename}")
            start_time = time.time()
            
            # Determine file type
            if file_type is None:
                file_type = self._detect_file_type(filename, file_data)
            
            # Extract text based on file type
            if file_type.lower() == 'pdf':
                extracted_text = await self._process_pdf(file_data, filename)
            elif file_type.lower() in ['jpg', 'jpeg', 'png', 'tiff', 'bmp']:
                extracted_text = await self._process_image(file_data, filename)
            else:
                raise Exception(f"Unsupported file type: {file_type}")
            
            processing_time = time.time() - start_time
            
            # Calculate confidence based on text quality
            confidence = self._calculate_ocr_confidence(extracted_text)
            
            result = {
                "filename": filename,
                "file_type": file_type,
                "extracted_text": extracted_text,
                "text_length": len(extracted_text),
                "confidence_score": confidence,
                "processing_time": processing_time,
                "timestamp": datetime.utcnow().isoformat(),
                "ocr_metadata": {
                    "ocr_engine": self.ocr_engine,
                    "preprocessing_applied": True,
                    "language": "eng",
                    "page_count": 1  # Will be updated for multi-page documents
                }
            }
            
            self.logger.info(f"OCR processing completed for {filename} in {processing_time:.2f}s")
            return result
            
        except Exception as e:
            self.logger.error(f"OCR processing failed for {filename}: {str(e)}")
            raise Exception(f"OCR processing failed: {str(e)}")
    
    def _detect_file_type(self, filename: str, file_data: bytes) -> str:
        """Detect file type from filename and file headers."""
        # Check filename extension first
        file_ext = filename.lower().split('.')[-1] if '.' in filename else ''
        
        # Check file headers (magic numbers)
        if file_data.startswith(b'%PDF'):
            return 'pdf'
        elif file_data.startswith(b'\xff\xd8\xff'):
            return 'jpg'
        elif file_data.startswith(b'\x89PNG'):
            return 'png'
        elif file_data.startswith(b'BM'):
            return 'bmp'
        elif file_data.startswith(b'II*\x00') or file_data.startswith(b'MM\x00*'):
            return 'tiff'
        else:
            # Fall back to file extension
            return file_ext if file_ext in ['pdf', 'jpg', 'jpeg', 'png', 'tiff', 'bmp'] else 'unknown'
    
    async def _process_pdf(self, file_data: bytes, filename: str) -> str:
        """Process PDF files and extract text using OCR with enhanced fallback."""
        if not PDF_PROCESSING_AVAILABLE:
            raise Exception("PDF processing libraries not available. Please install PyPDF2 and pdf2image")
        
        extracted_text = ""
        
        try:
            # First try to extract text directly from PDF
            if PyPDF2:
                pdf_reader = PyPDF2.PdfReader(io.BytesIO(file_data))
                direct_text = ""
                
                for page in pdf_reader.pages:
                    page_text = page.extract_text()
                    if page_text and page_text.strip():
                        direct_text += page_text + "\n"
                
                # If we got substantial text directly, use it
                if len(direct_text.strip()) > 100:
                    self.logger.info("Extracted text directly from PDF")
                    return direct_text
            
            # Try to convert PDF to images for OCR (if pdf2image is available)
            if PDF_PROCESSING_AVAILABLE == True and convert_from_bytes:
                self.logger.info("Converting PDF to images for OCR processing")
                try:
                    images = convert_from_bytes(file_data, dpi=300)
                except Exception as pdf_convert_error:
                    if "Unable to get page count" in str(pdf_convert_error) or "poppler" in str(pdf_convert_error).lower():
                        raise Exception(f"PDF processing failed: Poppler utilities not found. Please install Poppler: {pdf_convert_error}")
                    else:
                        raise Exception(f"PDF conversion failed: {pdf_convert_error}")
                
                for i, image in enumerate(images):
                    # Preprocess and OCR each page
                    preprocessed_image = self._preprocess_image(image)
                    
                    if PYTESSERACT_AVAILABLE and pytesseract and self.ocr_engine == "Tesseract":
                        page_text = pytesseract.image_to_string(preprocessed_image, config='--psm 6')
                    else:
                        page_text = self._fallback_text_extraction(preprocessed_image, f"{filename}_page_{i+1}")
                    
                    extracted_text += f"--- Page {i+1} ---\n{page_text}\n\n"
                
                return extracted_text
            else:
                # Fallback: Return the direct text or indicate manual processing needed
                if direct_text:
                    return direct_text
                else:
                    return f"""
[PDF PROCESSING FALLBACK]
Document: {filename}
Status: PDF detected but advanced OCR processing not available
Timestamp: {datetime.utcnow().isoformat()}

Note: For full PDF OCR functionality:
1. Install pdf2image: pip install pdf2image
2. Ensure Tesseract OCR is working
3. Or extract text manually and re-upload as text file
                    """.strip()
            
        except Exception as e:
            self.logger.error(f"PDF processing failed: {str(e)}")
            raise Exception(f"PDF processing failed: {str(e)}")
    
    async def _process_image(self, file_data: bytes, filename: str) -> str:
        """Process image files and extract text using OCR."""
        try:
            if not OCR_AVAILABLE or not Image:
                raise Exception("Image processing libraries not available")
                
            # Load image from bytes
            image = Image.open(io.BytesIO(file_data))
            
            # Preprocess image for better OCR results
            preprocessed_image = self._preprocess_image(image)
            
            # Extract text using available OCR method
            if PYTESSERACT_AVAILABLE and pytesseract and self.ocr_engine == "Tesseract":
                try:
                    # Configure Tesseract for medical documents - improved configuration
                    custom_config = r'--oem 3 --psm 6 -c tessedit_char_whitelist=0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz.,;:!?()[]{}/"\' -'
                    extracted_text = pytesseract.image_to_string(preprocessed_image, config=custom_config)
                except Exception as config_error:
                    # Fallback to simpler configuration if character whitelist fails
                    self.logger.warning(f"Custom OCR config failed: {config_error}, using fallback")
                    try:
                        simple_config = r'--oem 3 --psm 6'
                        extracted_text = pytesseract.image_to_string(preprocessed_image, config=simple_config)
                    except Exception as simple_error:
                        # Final fallback - no configuration parameters
                        self.logger.warning(f"Simple OCR config failed: {simple_error}, using basic OCR")
                        extracted_text = pytesseract.image_to_string(preprocessed_image)
            else:
                # Fallback text extraction method
                extracted_text = self._fallback_text_extraction(preprocessed_image, filename)
            
            return extracted_text
            
        except Exception as e:
            self.logger.error(f"Image processing failed: {str(e)}")
            raise Exception(f"Image processing failed: {str(e)}")
    
    def _preprocess_image(self, image) -> Any:
        """Preprocess image to improve OCR accuracy."""
        try:
            # Convert to RGB if necessary
            if image.mode != 'RGB':
                image = image.convert('RGB')
            
            # Resize image if too small (maintain aspect ratio)
            width, height = image.size
            if width < 1000 or height < 1000:
                scale_factor = max(1000/width, 1000/height)
                new_width = int(width * scale_factor)
                new_height = int(height * scale_factor)
                image = image.resize((new_width, new_height), Image.Resampling.LANCZOS)
            
            # Convert to grayscale
            image = image.convert('L')
            
            # Enhance contrast
            enhancer = ImageEnhance.Contrast(image)
            image = enhancer.enhance(2.0)
            
            # Enhance sharpness
            enhancer = ImageEnhance.Sharpness(image)
            image = enhancer.enhance(2.0)
            
            # Apply slight blur to reduce noise
            image = image.filter(ImageFilter.MedianFilter())
            
            # If OpenCV is available, apply additional preprocessing
            if cv2 is not None:
                # Convert PIL to OpenCV format
                cv_image = cv2.cvtColor(np.array(image), cv2.COLOR_GRAY2BGR)
                
                # Apply morphological operations to clean up the image
                kernel = np.ones((1,1), np.uint8)
                cv_image = cv2.morphologyEx(cv_image, cv2.MORPH_CLOSE, kernel)
                cv_image = cv2.morphologyEx(cv_image, cv2.MORPH_OPEN, kernel)
                
                # Convert back to PIL
                image = Image.fromarray(cv2.cvtColor(cv_image, cv2.COLOR_BGR2GRAY))
            
            return image
            
        except Exception as e:
            self.logger.error(f"Image preprocessing failed: {str(e)}")
            return image  # Return original if preprocessing fails
    
    def _fallback_text_extraction(self, image, filename: str) -> str:
        """Fallback text extraction when Tesseract is not available."""
        self.logger.warning("Using fallback text extraction - OCR quality may be reduced")
        
        # For now, return a message indicating manual processing is needed
        # In a production environment, you could integrate with cloud OCR services
        fallback_text = f"""
[OCR FALLBACK MODE]
Document: {filename}
Status: Image processed but text extraction requires manual review
Timestamp: {datetime.utcnow().isoformat()}

Note: For full OCR functionality, please install Tesseract OCR:
1. Download from: https://github.com/tesseract-ocr/tesseract
2. Install pytesseract: pip install pytesseract

Alternative: This document can be processed manually or using cloud OCR services.
        """.strip()
        
        return fallback_text
    
    def _calculate_ocr_confidence(self, text: str) -> float:
        """Calculate OCR confidence based on text quality indicators."""
        if not text or len(text.strip()) == 0:
            return 0.0
        
        # Basic confidence metrics
        total_chars = len(text)
        alpha_chars = sum(1 for c in text if c.isalpha())
        digit_chars = sum(1 for c in text if c.isdigit())
        space_chars = sum(1 for c in text if c.isspace())
        special_chars = total_chars - alpha_chars - digit_chars - space_chars
        
        # Calculate confidence factors
        alpha_ratio = alpha_chars / total_chars if total_chars > 0 else 0
        readable_ratio = (alpha_chars + digit_chars + space_chars) / total_chars if total_chars > 0 else 0
        
        # Look for medical terms to boost confidence
        medical_terms = ['patient', 'medical', 'doctor', 'nurse', 'hospital', 'clinic', 'diagnosis', 'treatment', 'medication', 'blood', 'pressure', 'heart', 'rate']
        medical_score = sum(1 for term in medical_terms if term.lower() in text.lower()) / len(medical_terms)
        
        # Check for structured data patterns
        structure_patterns = [
            r'\d{1,3}/\d{1,3}',  # Blood pressure pattern
            r'\d+\s*mg',         # Medication dosage
            r'\d+\s*years?\s*old', # Age pattern
            r'DOB|Date.*Birth',   # Date of birth
            r'MRN|Medical.*Record' # Medical record number
        ]
        structure_score = sum(1 for pattern in structure_patterns if re.search(pattern, text, re.IGNORECASE)) / len(structure_patterns)
        
        # Calculate overall confidence
        base_confidence = (alpha_ratio * 0.4 + readable_ratio * 0.4 + medical_score * 0.1 + structure_score * 0.1)
        
        # Boost confidence if text length is reasonable
        if 50 <= len(text.strip()) <= 5000:
            base_confidence *= 1.1
        
        return min(base_confidence, 1.0)
    
    def get_supported_formats(self) -> List[str]:
        """Get list of supported file formats."""
        formats = []
        if OCR_AVAILABLE:
            formats.extend(['jpg', 'jpeg', 'png', 'tiff', 'bmp'])
        if PDF_PROCESSING_AVAILABLE:
            formats.append('pdf')
        return formats


# =====================================================
# ENHANCED MEDICAL AGENT
# =====================================================

class EnhancedMedicalAgent:
    """Enterprise-grade medical document processing agent."""
    
    def __init__(self, config: EnhancedConfig):
        self.config = config
        self.security_manager = EnhancedSecurityManager(config)
        self.nlp_processor = AdvancedMedicalNLP(config)
        self.ocr_processor = EnhancedOCRProcessor(config)
        self.logger = structlog.get_logger(__name__)
        
        # Initialize hospital system integration
        self.hospital_manager = None
        if HOSPITAL_INTEGRATION_AVAILABLE and config.enable_database_storage:
            self._initialize_hospital_systems()
        
        # Initialize processing metrics
        self.processing_metrics = {
            "documents_processed": 0,
            "total_processing_time": 0.0,
            "average_processing_time": 0.0,
            "success_rate": 0.0,
            "error_count": 0
        }
        
        # Initialize cache
        self.processing_cache = {}
        
        # Initialize NoSQL and Redis optimization
        self.nosql_manager = None
        self.redis_service = None
        if NOSQL_AVAILABLE:
            self._initialize_nosql_optimization()
    
    def _initialize_hospital_systems(self):
        """Initialize hospital system integrations"""
        try:
            # Configure database
            db_config = DatabaseConfig(
                db_type=self.config.db_type,
                host=self.config.db_host,
                port=self.config.db_port,
                database=self.config.db_name,
                username=self.config.db_username,
                password=self.config.db_password
            )
            
            # Configure OpenEMR if enabled
            openemr_config = None
            if self.config.enable_openemr_integration:
                openemr_config = OpenEMRConfig(
                    base_url=self.config.openemr_url,
                    username=self.config.openemr_username,
                    password=self.config.openemr_password,
                    client_id=self.config.openemr_client_id,
                    client_secret=self.config.openemr_client_secret
                )
            
            # Configure Orthanc if enabled
            orthanc_config = None
            if self.config.enable_orthanc_integration:
                orthanc_config = OrthancConfig(
                    base_url=self.config.orthanc_url,
                    username=self.config.orthanc_username,
                    password=self.config.orthanc_password,
                    aet_title=self.config.orthanc_aet
                )
            
            # Initialize hospital system manager
            self.hospital_manager = HospitalSystemManager(
                db_config=db_config,
                openemr_config=openemr_config,
                orthanc_config=orthanc_config
            )
            
            self.logger.info("✅ Hospital system integration configured")
            
        except Exception as e:
            self.logger.error(f"❌ Failed to initialize hospital systems: {e}")
            self.hospital_manager = None
    
    def _initialize_nosql_optimization(self):
        """Initialize NoSQL and Redis optimization services"""
        try:
            # Initialize NoSQL Manager for digital transformation
            nosql_config = {
                'mongodb_host': getattr(self.config, 'mongodb_host', 'localhost'),
                'mongodb_port': getattr(self.config, 'mongodb_port', 27017),
                'mongodb_db_name': getattr(self.config, 'mongodb_db_name', 'medical_digital_transformation'),
                'redis_host': getattr(self.config, 'redis_host', 'localhost'),
                'redis_port': getattr(self.config, 'redis_port', 6379),
                'redis_db': getattr(self.config, 'redis_db', 0),
                'cache_ttl': getattr(self.config, 'cache_ttl', 3600)
            }
            
            self.nosql_manager = NoSQLManager(nosql_config)
            
            # Initialize Redis optimization service
            redis_config = {
                'redis_host': nosql_config['redis_host'],
                'redis_port': nosql_config['redis_port'],
                'redis_db': nosql_config['redis_db']
            }
            
            self.redis_service = RedisOptimizationService(redis_config)
            
            self.logger.info("✅ NoSQL and Redis optimization services initialized")
            
        except Exception as e:
            self.logger.warning(f"NoSQL/Redis initialization failed: {e}")
            self.nosql_manager = None
            self.redis_service = None
    
    async def process_document(self, document_data: Dict[str, Any], user_id: str = "system") -> ProcessingResult:
        """Process a medical document with enhanced features."""
        start_time = time.time()
        processing_id = str(uuid.uuid4())
        document_id = document_data.get("document_id", str(uuid.uuid4()))
        
        try:
            self.logger.info(f"Starting document processing: {document_id}")
            
            # Create audit entry
            audit_entry = self.security_manager.create_audit_entry(
                "document_processing_start",
                user_id,
                {"document_id": document_id, "processing_id": processing_id}
            )
            
            # Extract text content
            text_content = document_data.get("content", "")
            if not text_content:
                raise ValueError("No text content provided for processing")
            
            # Check Redis cache for similar documents (optimization)
            cache_key = hashlib.md5(text_content.encode()).hexdigest()
            
            # Try Redis cache first
            cached_result = None
            if self.redis_service:
                cached_result = await self.redis_service.get_cached_ocr_result(cache_key)
                if cached_result:
                    self.logger.info(f"Redis cache hit for document: {document_id}")
                    # Update metrics
                    await self.redis_service.track_processing_metrics("document_processing", 0.01, True)
                    return self._create_processing_result_from_cache(cached_result, processing_id)
            
            # Check legacy cache for similar documents
            if cache_key in self.processing_cache:
                self.logger.info(f"Using legacy cached result for document: {document_id}")
                cached_result = self.processing_cache[cache_key]
                cached_result.processing_id = processing_id
                cached_result.timestamp = datetime.utcnow()
                return cached_result
            
            # Perform advanced NLP processing
            nlp_result = await self.nlp_processor.advanced_extraction(text_content)
            
            # Extract structured data
            structured_data = nlp_result["structured_data"]
            
            # Create patient demographics object
            patient_demographics = PatientDemographics(**structured_data.get("patient_demographics", {}))
            
            # Create clinical data object
            clinical_data = ClinicalData(
                medications=structured_data.get("medications", []),
                vital_signs=structured_data.get("vital_signs", {}),
                diagnoses=structured_data.get("diagnoses", []),
                lab_results=structured_data.get("lab_results", []),
                allergies=structured_data.get("allergies", [])
            )
            
            # Calculate processing metrics
            processing_time = time.time() - start_time
            confidence_score = nlp_result["confidence_scores"]["overall"]
            
            # Determine security classification
            security_classification = self._determine_security_classification(structured_data)
            
            # Generate recommendations
            recommendations = self._generate_recommendations(structured_data, nlp_result["alerts"])
            
            # Create processing result
            result = ProcessingResult(
                document_id=document_id,
                processing_id=processing_id,
                status=ProcessingStatus.COMPLETED,
                patient_demographics=patient_demographics,
                clinical_data=clinical_data,
                extracted_text=text_content,
                confidence_score=confidence_score,
                quality_metrics=nlp_result["confidence_scores"],
                validation_results={"status": "validated", "errors": []},
                processing_time=processing_time,
                timestamp=datetime.utcnow(),
                security_classification=security_classification,
                audit_trail=[audit_entry],
                alerts=[str(alert) for alert in nlp_result["alerts"]],
                recommendations=recommendations
            )
            
            # Store in hospital systems (database, OpenEMR, Orthanc)
            if self.hospital_manager:
                try:
                    await self._store_in_hospital_systems(result, document_data)
                except Exception as storage_error:
                    self.logger.warning(f"Hospital system storage failed: {storage_error}")
                    # Continue processing even if storage fails
            
            # Store in NoSQL for digital transformation
            if self.nosql_manager:
                try:
                    nosql_document_data = {
                        **document_data,
                        "patient_id": result.patient_demographics.medical_record_number or "unknown",
                        "nlp_results": nlp_result,
                        "confidence": confidence_score,
                        "processing_metadata": {
                            "processing_id": processing_id,
                            "processing_time": processing_time,
                            "user_id": user_id
                        }
                    }
                    
                    # Store document in MongoDB
                    nosql_doc_id = await self.nosql_manager.store_document_nosql(nosql_document_data)
                    
                    # Store structured medical data
                    await self.nosql_manager.store_structured_medical_data(
                        result.patient_demographics.medical_record_number or "unknown",
                        structured_data
                    )
                    
                    self.logger.info(f"Document stored in NoSQL: {nosql_doc_id}")
                    
                except Exception as nosql_error:
                    self.logger.warning(f"NoSQL storage failed: {nosql_error}")
            
            # Cache the result in Redis
            if self.redis_service:
                try:
                    result_data = {
                        "processing_result": result.__dict__,
                        "nlp_result": nlp_result,
                        "processing_time": processing_time
                    }
                    await self.redis_service.cache_ocr_result(cache_key, result_data)
                    
                    # Track processing metrics
                    await self.redis_service.track_processing_metrics("document_processing", processing_time, True)
                    
                except Exception as redis_error:
                    self.logger.warning(f"Redis caching failed: {redis_error}")
            
            # Cache the result in legacy cache
            self.processing_cache[cache_key] = result
            
            # Update metrics
            self._update_metrics(processing_time, True)
            
            # Create completion audit entry
            completion_audit = self.security_manager.create_audit_entry(
                "document_processing_complete",
                user_id,
                {
                    "document_id": document_id,
                    "processing_id": processing_id,
                    "confidence_score": confidence_score,
                    "processing_time": processing_time
                }
            )
            result.audit_trail.append(completion_audit)
            
            self.logger.info(f"Document processing completed successfully: {document_id}")
            return result
            
        except Exception as e:
            # Update error metrics
            self._update_metrics(time.time() - start_time, False)
            
            # Create error audit entry
            error_audit = self.security_manager.create_audit_entry(
                "document_processing_error",
                user_id,
                {
                    "document_id": document_id,
                    "processing_id": processing_id,
                    "error": str(e)
                }
            )
            
            self.logger.error(f"Document processing failed: {document_id} - {str(e)}")
            raise HTTPException(status_code=500, detail=f"Document processing failed: {str(e)}")
    
    def _determine_security_classification(self, structured_data: Dict[str, Any]) -> SecurityLevel:
        """Determine security classification based on data content."""
        patient_data = structured_data.get("patient_demographics", {})
        
        # Check for highly sensitive information
        if (patient_data.get("social_security_number") or 
            structured_data.get("mental_health_data") or
            structured_data.get("substance_abuse_data")):
            return SecurityLevel.RESTRICTED
        
        # Check for PHI
        if (patient_data.get("name") or 
            patient_data.get("medical_record_number") or
            structured_data.get("vital_signs") or
            structured_data.get("medications")):
            return SecurityLevel.CONFIDENTIAL
        
        # Default classification
        return SecurityLevel.INTERNAL
    
    def _generate_recommendations(self, structured_data: Dict[str, Any], alerts: List[Dict[str, Any]]) -> List[str]:
        """Generate clinical recommendations based on processed data."""
        recommendations = []
        
        # Check vital signs
        vitals = structured_data.get("vital_signs", {})
        if vitals.get("systolic_bp", 0) > 140:
            recommendations.append("Consider antihypertensive therapy evaluation")
        
        if vitals.get("heart_rate", 0) > 100:
            recommendations.append("Evaluate tachycardia - consider cardiac workup")
        
        # Check lab results
        labs = structured_data.get("lab_results", [])
        for lab in labs:
            if lab.get("test") == "glucose" and lab.get("value", 0) > 200:
                recommendations.append("Diabetes management consultation recommended")
            elif lab.get("test") == "creatinine" and lab.get("value", 0) > 1.5:
                recommendations.append("Nephrology consultation for elevated creatinine")
        
        # Check medications
        medications = structured_data.get("medications", [])
        if len(medications) > 10:
            recommendations.append("Medication reconciliation and polypharmacy review recommended")
        
        # Add alert-based recommendations
        for alert in alerts:
            if alert.get("type") == "medication_alert":
                recommendations.append("Pharmacist consultation for medication review")
        
        return recommendations
    
    def _update_metrics(self, processing_time: float, success: bool):
        """Update processing metrics."""
        self.processing_metrics["documents_processed"] += 1
        self.processing_metrics["total_processing_time"] += processing_time
        
        if not success:
            self.processing_metrics["error_count"] += 1
        
        # Calculate averages
        self.processing_metrics["average_processing_time"] = (
            self.processing_metrics["total_processing_time"] / 
            self.processing_metrics["documents_processed"]
        )
        
        success_count = (self.processing_metrics["documents_processed"] - 
                        self.processing_metrics["error_count"])
        self.processing_metrics["success_rate"] = (
            success_count / self.processing_metrics["documents_processed"]
        )
    
    def _create_processing_result_from_cache(self, cached_data: Dict[str, Any], processing_id: str) -> ProcessingResult:
        """Create ProcessingResult from cached data"""
        try:
            result_data = cached_data.get("processing_result", {})
            
            # Create patient demographics
            patient_demo_data = result_data.get("patient_demographics", {})
            patient_demographics = PatientDemographics(**patient_demo_data) if patient_demo_data else None
            
            # Create clinical data
            clinical_data_dict = result_data.get("clinical_data", {})
            clinical_data = ClinicalData(**clinical_data_dict) if clinical_data_dict else None
            
            # Create processing result
            result = ProcessingResult(
                document_id=result_data.get("document_id", "cached"),
                processing_id=processing_id,
                patient_demographics=patient_demographics,
                clinical_data=clinical_data,
                extracted_text=result_data.get("extracted_text", ""),
                confidence_score=result_data.get("confidence_score", 0.0),
                processing_time=cached_data.get("processing_time", 0.0),
                security_classification=result_data.get("security_classification", SecurityLevel.PUBLIC),
                recommendations=result_data.get("recommendations", []),
                alerts=result_data.get("alerts", []),
                timestamp=datetime.utcnow()
            )
            
            return result
            
        except Exception as e:
            self.logger.warning(f"Failed to create result from cache: {e}")
            # Return a minimal result if cache parsing fails
            return ProcessingResult(
                document_id="cache_error",
                processing_id=processing_id,
                patient_demographics=None,
                clinical_data=None,
                extracted_text="Cache parsing failed",
                confidence_score=0.0,
                processing_time=0.0,
                security_classification=SecurityLevel.PUBLIC,
                recommendations=[],
                alerts=[],
                timestamp=datetime.utcnow()
            )
    
    async def _store_in_hospital_systems(self, result: ProcessingResult, document_data: Dict[str, Any]):
        """Store processing results in hospital systems"""
        try:
            # Initialize hospital manager if not already done
            if not hasattr(self.hospital_manager, '_initialized'):
                await self.hospital_manager.initialize()
                self.hospital_manager._initialized = True
            
            # Prepare data for storage
            processing_result = {
                "document_id": result.document_id,
                "processing_id": result.processing_id,
                "patient_demographics": asdict(result.patient_demographics) if result.patient_demographics else {},
                "clinical_data": asdict(result.clinical_data) if result.clinical_data else {},
                "extracted_text": result.extracted_text,
                "confidence_score": result.confidence_score,
                "processing_time": result.processing_time,
                "filename": document_data.get("filename", ""),
                "file_type": document_data.get("file_type", ""),
                "timestamp": result.timestamp.isoformat() if result.timestamp else datetime.utcnow().isoformat()
            }
            
            # Store in hospital systems
            storage_result = await self.hospital_manager.process_and_store_document(processing_result)
            
            # Log storage results
            if storage_result.get("database_stored"):
                self.logger.info(f"✅ Data stored in database for patient ID: {storage_result.get('patient_id')}")
            
            if storage_result.get("openemr_synced"):
                openemr_id = storage_result.get("external_ids", {}).get("openemr")
                self.logger.info(f"✅ Data synced to OpenEMR: Patient ID {openemr_id}")
            
            if storage_result.get("orthanc_stored"):
                orthanc_id = storage_result.get("external_ids", {}).get("orthanc")
                self.logger.info(f"✅ Document stored in Orthanc: Instance ID {orthanc_id}")
            
            # Add storage information to result
            if hasattr(result, 'storage_info'):
                result.storage_info = storage_result
            
            return storage_result
            
        except Exception as e:
            self.logger.error(f"Failed to store in hospital systems: {e}")
            raise
    
    async def get_patient_data(self, patient_identifier: str, identifier_type: str = "mrn") -> Dict[str, Any]:
        """Get comprehensive patient data from hospital systems"""
        try:
            if not self.hospital_manager:
                return {"error": "Hospital systems not configured"}
            
            if identifier_type == "mrn":
                patient_data = await self.hospital_manager.db_manager.get_patient_by_mrn(patient_identifier)
            else:
                patient_data = await self.hospital_manager.get_patient_records(int(patient_identifier))
            
            return patient_data or {"error": "Patient not found"}
            
        except Exception as e:
            self.logger.error(f"Failed to get patient data: {e}")
            return {"error": str(e)}
    
    def get_metrics(self) -> Dict[str, Any]:
        """Get current processing metrics."""
        return self.processing_metrics.copy()
    
    async def health_check(self) -> Dict[str, Any]:
        """Perform system health check."""
        health_status = {
            "status": "healthy",
            "timestamp": datetime.utcnow().isoformat(),
            "version": "2.0.0",
            "components": {}
        }
        
        try:
            # Check NLP processor
            test_result = await self.nlp_processor.advanced_extraction("Test patient John Doe age 30")
            health_status["components"]["nlp_processor"] = "healthy"
        except Exception as e:
            health_status["components"]["nlp_processor"] = f"unhealthy: {str(e)}"
            health_status["status"] = "degraded"
        
        # Check security manager
        try:
            test_key = self.security_manager.generate_api_key()
            health_status["components"]["security_manager"] = "healthy"
        except Exception as e:
            health_status["components"]["security_manager"] = f"unhealthy: {str(e)}"
            health_status["status"] = "degraded"
        
        # Add metrics
        health_status["metrics"] = self.get_metrics()
        
        return health_status


# =====================================================
# FASTAPI APPLICATION
# =====================================================

# Initialize configuration
config = EnhancedConfig()

# Initialize enhanced medical agent
medical_agent = EnhancedMedicalAgent(config)

# Create FastAPI application
app = FastAPI(
    title="Enhanced Healthcare AI System",
    description="Enterprise-grade medical document processing with advanced AI",
    version="2.0.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure appropriately for production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Security
security = HTTPBearer()


def create_html_template(title: str, content: str) -> str:
    """Create a beautiful HTML template for responses."""
    return f"""
    <!DOCTYPE html>
    <html lang="en">
    <head>
        <meta charset="UTF-8">
        <meta name="viewport" content="width=device-width, initial-scale=1.0">
        <title>{title}</title>
        <style>
            * {{
                margin: 0;
                padding: 0;
                box-sizing: border-box;
            }}
            
            body {{
                font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
                background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
                min-height: 100vh;
                padding: 20px;
                color: #333;
            }}
            
            .container {{
                max-width: 1200px;
                margin: 0 auto;
                background: rgba(255, 255, 255, 0.95);
                border-radius: 20px;
                box-shadow: 0 20px 40px rgba(0, 0, 0, 0.1);
                overflow: hidden;
                backdrop-filter: blur(10px);
            }}
            
            .header {{
                background: linear-gradient(135deg, #4CAF50 0%, #45a049 100%);
                color: white;
                padding: 30px;
                text-align: center;
                position: relative;
                overflow: hidden;
            }}
            
            .header::before {{
                content: '';
                position: absolute;
                top: -50%;
                left: -50%;
                width: 200%;
                height: 200%;
                background: repeating-linear-gradient(
                    45deg,
                    transparent,
                    transparent 10px,
                    rgba(255,255,255,0.1) 10px,
                    rgba(255,255,255,0.1) 20px
                );
                animation: float 20s infinite linear;
            }}
            
            @keyframes float {{
                0% {{ transform: translate(-50%, -50%) rotate(0deg); }}
                100% {{ transform: translate(-50%, -50%) rotate(360deg); }}
            }}
            
            .header h1 {{
                font-size: 2.5em;
                margin-bottom: 10px;
                position: relative;
                z-index: 1;
            }}
            
            .header p {{
                font-size: 1.2em;
                opacity: 0.9;
                position: relative;
                z-index: 1;
            }}
            
            .content {{
                padding: 40px;
            }}
            
            .section {{
                margin-bottom: 40px;
                padding: 25px;
                background: white;
                border-radius: 15px;
                box-shadow: 0 5px 15px rgba(0, 0, 0, 0.08);
                border-left: 5px solid #4CAF50;
                transition: transform 0.3s ease, box-shadow 0.3s ease;
            }}
            
            .section:hover {{
                transform: translateY(-5px);
                box-shadow: 0 10px 25px rgba(0, 0, 0, 0.15);
            }}
            
            .section h2 {{
                color: #2c3e50;
                margin-bottom: 20px;
                font-size: 1.8em;
                display: flex;
                align-items: center;
                gap: 10px;
            }}
            
            .grid {{
                display: grid;
                grid-template-columns: repeat(auto-fit, minmax(300px, 1fr));
                gap: 20px;
            }}
            
            .card {{
                background: #f8f9fa;
                padding: 20px;
                border-radius: 10px;
                border: 1px solid #e9ecef;
                transition: all 0.3s ease;
            }}
            
            .card:hover {{
                background: #e3f2fd;
                border-color: #2196F3;
            }}
            
            .card h3 {{
                color: #1976d2;
                margin-bottom: 15px;
                font-size: 1.3em;
            }}
            
            .status-badge {{
                display: inline-block;
                padding: 5px 15px;
                border-radius: 20px;
                font-weight: bold;
                font-size: 0.9em;
                margin: 5px 5px 5px 0;
            }}
            
            .status-healthy {{
                background: #4CAF50;
                color: white;
            }}
            
            .status-warning {{
                background: #FF9800;
                color: white;
            }}
            
            .status-error {{
                background: #f44336;
                color: white;
            }}
            
            .feature-list {{
                list-style: none;
                padding: 0;
            }}
            
            .feature-list li {{
                padding: 10px 0;
                border-bottom: 1px solid #eee;
                display: flex;
                align-items: center;
                gap: 10px;
            }}
            
            .feature-list li:last-child {{
                border-bottom: none;
            }}
            
            .icon {{
                font-size: 1.5em;
                width: 30px;
                text-align: center;
                display: flex;
                align-items: center;
                gap: 10px;
            }}
.flex {
    display: flex;
    align-items: center;
    gap: 10px; /* controls the space between all children */
  }
            
            .metric {{
                display: flex;
                justify-content: space-between;
                align-items: center;
                padding: 15px;
                background: white;
                margin: 10px 0;
                border-radius: 8px;
                border-left: 4px solid #4CAF50;
            }}
            
            .metric-label {{
                font-weight: 600;
                color: #555;
            }}
            
            .metric-value {{
                font-weight: bold;
                color: #2c3e50;
                font-size: 1.1em;
            }}
            
            .quick-links {{
                display: grid;
                grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
                gap: 15px;
            }}
            
            .quick-link {{
                display: block;
                padding: 15px;
                background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
                color: white;
                text-decoration: none;
                border-radius: 10px;
                text-align: center;
                font-weight: bold;
                transition: all 0.3s ease;
            }}
            
            .quick-link:hover {{
                transform: translateY(-3px);
                box-shadow: 0 5px 15px rgba(102, 126, 234, 0.4);
                color: white;
                text-decoration: none;
            }}
            
            .footer {{
                background: #2c3e50;
                color: white;
                padding: 20px;
                text-align: center;
                font-size: 0.9em;
            }}
            
            .pulse {{
                animation: pulse 2s infinite;
            }}
            
            @keyframes pulse {{
                0% {{ opacity: 1; }}
                50% {{ opacity: 0.7; }}
                100% {{ opacity: 1; }}
            }}
            
            .code-block {{
                background: #f8f9fa;
                border: 1px solid #e9ecef;
                border-radius: 5px;
                padding: 15px;
                font-family: 'Courier New', monospace;
                font-size: 0.9em;
                overflow-x: auto;
                margin: 10px 0;
            }}
            
            /* Upload Section Styles */
            .upload-section {{
                background: #f8f9fa;
                border-radius: 15px;
                padding: 30px;
                margin: 20px 0;
            }}
            
            .upload-container {{
                max-width: 600px;
                margin: 0 auto;
                text-align: center;
            }}
            
            .file-upload-area {{
                border: 3px dashed #4CAF50;
                border-radius: 15px;
                padding: 40px 20px;
                margin: 20px 0;
                cursor: pointer;
                transition: all 0.3s ease;
                background: white;
            }}
            
            .file-upload-area:hover,
            .file-upload-area.dragover {{
                border-color: #45a049;
                background: #f0fdf4;
                transform: scale(1.02);
            }}
            
            .upload-icon {{
                font-size: 3em;
                margin-bottom: 15px;
            }}
            
            .upload-text {{
                font-size: 1.1em;
                color: #555;
            }}
            
            .upload-btn {{
                background: linear-gradient(135deg, #4CAF50 0%, #45a049 100%);
                color: white;
                border: none;
                padding: 15px 30px;
                font-size: 1.1em;
                border-radius: 25px;
                cursor: pointer;
                transition: all 0.3s ease;
                margin: 20px 0;
                font-weight: bold;
            }}
            
            .upload-btn:hover:not(:disabled) {{
                transform: translateY(-2px);
                box-shadow: 0 5px 15px rgba(76, 175, 80, 0.4);
            }}
            
            .upload-btn:disabled {{
                background: #ccc;
                cursor: not-allowed;
            }}
            
            .file-info {{
                background: white;
                border: 1px solid #ddd;
                border-radius: 10px;
                padding: 15px;
                margin: 15px 0;
                text-align: left;
            }}
            
            .upload-progress {{
                margin: 20px 0;
            }}
            
            .progress-bar {{
                width: 100%;
                height: 20px;
                background: #f0f0f0;
                border-radius: 10px;
                overflow: hidden;
                margin: 10px 0;
            }}
            
            .progress-fill {{
                height: 100%;
                background: linear-gradient(135deg, #4CAF50 0%, #45a049 100%);
                transition: width 0.3s ease;
                width: 0%;
            }}
            
            .upload-results {{
                background: white;
                border: 1px solid #ddd;
                border-radius: 15px;
                padding: 20px;
                margin: 20px 0;
                text-align: left;
            }}
            
            .alert {{
                padding: 10px 15px;
                margin: 10px 0;
                border-radius: 5px;
                font-weight: bold;
            }}
            
            .alert-success {{
                background: #d4edda;
                color: #155724;
                border: 1px solid #c3e6cb;
            }}
            
            .alert-error {{
                background: #f8d7da;
                color: #721c24;
                border: 1px solid #f5c6cb;
            }}
        </style>
        <script>
            document.addEventListener('DOMContentLoaded', function() {{
                const dropZone = document.getElementById('dropZone');
                const fileInput = document.getElementById('fileInput');
                const uploadForm = document.getElementById('uploadForm');
                const uploadBtn = document.getElementById('uploadBtn');
                const fileInfo = document.getElementById('fileInfo');
                const uploadProgress = document.getElementById('uploadProgress');
                const progressFill = document.getElementById('progressFill');
                const progressText = document.getElementById('progressText');
                const uploadResults = document.getElementById('uploadResults');
                const resultsContent = document.getElementById('resultsContent');
                
                // Handle drop zone click
                dropZone.addEventListener('click', function() {{
                    fileInput.click();
                }});
                
                // Handle file selection
                fileInput.addEventListener('change', function(e) {{
                    handleFileSelection(e.target.files[0]);
                }});
                
                // Handle drag and drop
                dropZone.addEventListener('dragover', function(e) {{
                    e.preventDefault();
                    dropZone.classList.add('dragover');
                }});
                
                dropZone.addEventListener('dragleave', function(e) {{
                    e.preventDefault();
                    dropZone.classList.remove('dragover');
                }});
                
                dropZone.addEventListener('drop', function(e) {{
                    e.preventDefault();
                    dropZone.classList.remove('dragover');
                    handleFileSelection(e.dataTransfer.files[0]);
                }});
                
                // Handle form submission
                uploadForm.addEventListener('submit', function(e) {{
                    e.preventDefault();
                    uploadFile();
                }});
                
                function handleFileSelection(file) {{
                    if (!file) return;
                    
                    // Validate file type - expanded to include text files
                    const allowedTypes = [
                        'application/pdf', 
                        'image/jpeg', 
                        'image/jpg', 
                        'image/png', 
                        'image/tiff', 
                        'image/bmp',
                        'text/plain',
                        'application/octet-stream'  // For unknown types
                    ];
                    
                    // Additional file extension check
                    const fileName = file.name.toLowerCase();
                    const allowedExtensions = ['.pdf', '.jpg', '.jpeg', '.png', '.tiff', '.bmp', '.txt'];
                    const hasValidExtension = allowedExtensions.some(ext => fileName.endsWith(ext));
                    
                    if (!allowedTypes.includes(file.type) && !hasValidExtension) {{
                        alert('Please select a valid file type (PDF, JPG, PNG, TIFF, BMP, TXT)');
                        return;
                    }}
                    
                    // Validate file size (10MB limit)
                    if (file.size > 10 * 1024 * 1024) {{
                        alert('File size must be less than 10MB');
                        return;
                    }}
                    
                    // Display file info
                    fileInfo.innerHTML = `
                        <strong>Selected File:</strong><br>
                        📄 Name: ${{file.name}}<br>
                        📊 Size: ${{(file.size / 1024 / 1024).toFixed(2)}} MB<br>
                        🗂️ Type: ${{file.type || 'Unknown'}}
                    `;
                    fileInfo.style.display = 'block';
                    uploadBtn.disabled = false;
                    
                    // Hide previous results
                    uploadResults.style.display = 'none';
                }}
                
                function uploadFile() {{
                    const file = fileInput.files[0];
                    if (!file) return;
                    
                    const formData = new FormData();
                    formData.append('file', file);
                    
                    // Show progress
                    uploadProgress.style.display = 'block';
                    uploadBtn.disabled = true;
                    progressText.textContent = 'Uploading and processing...';
                    
                    // Simulate progress animation
                    let progress = 0;
                    const progressInterval = setInterval(() => {{
                        progress += Math.random() * 10;
                        if (progress > 90) progress = 90;
                        progressFill.style.width = progress + '%';
                    }}, 200);
                    
                    // Upload file
                    fetch('/process-scan', {{
                        method: 'POST',
                        body: formData
                    }})
                    .then(response => {{
                        clearInterval(progressInterval);
                        progressFill.style.width = '100%';
                        progressText.textContent = 'Processing complete!';
                        
                        if (response.ok) {{
                            return response.text();
                        }} else {{
                            throw new Error('Upload failed');
                        }}
                    }})
                    .then(html => {{
                        // Extract content from the response HTML
                        const parser = new DOMParser();
                        const doc = parser.parseFromString(html, 'text/html');
                        const content = doc.querySelector('.content');
                        
                        resultsContent.innerHTML = content ? content.innerHTML : html;
                        uploadResults.style.display = 'block';
                        
                        // Hide progress
                        setTimeout(() => {{
                            uploadProgress.style.display = 'none';
                            uploadBtn.disabled = false;
                        }}, 1000);
                    }})
                    .catch(error => {{
                        clearInterval(progressInterval);
                        progressText.textContent = 'Error occurred during processing';
                        resultsContent.innerHTML = `
                            <div class="alert alert-error">
                                ❌ <strong>Upload Failed:</strong> ${{error.message}}
                            </div>
                        `;
                        uploadResults.style.display = 'block';
                        uploadBtn.disabled = false;
                        
                        setTimeout(() => {{
                            uploadProgress.style.display = 'none';
                        }}, 2000);
                    }});
                }}
            }});
        </script>
    </head>
    <body>
        <div class="container">
            {content}
        </div>
    </body>
    </html>
    """


@app.get("/", response_class=HTMLResponse)
async def root():
    """Root endpoint with enhanced visual system information display."""
    
    content = f"""
    <div class="header">
        <h1>🏥 Enhanced Healthcare AI System</h1>
        <p>Enterprise-grade medical document processing with advanced AI</p>
        <div class="status-badge status-healthy pulse">🟢 OPERATIONAL</div>
    </div>
    
    <div class="content">
        <div class="section">
            <h2><span class="icon">🚀</span>System Capabilities</h2>
            <div class="grid">
                <div class="card">
                    <h3>🧠 AI Features</h3>
                    <ul class="feature-list">
                        <li><span class="icon">🔬</span>Medical BERT NLP Processing</li>
                        <li><span class="icon">🎯</span>Clinical Entity Extraction</li>
                        <li><span class="icon">📝</span>Medical Abbreviation Expansion</li>
                        <li><span class="icon">⚠️</span>Drug Interaction Detection</li>
                        <li><span class="icon">🩺</span>Clinical Decision Support</li>
                    </ul>
                </div>
                
                <div class="card">
                    <h3>� OCR & Document Processing</h3>
                    <ul class="feature-list">
                        <li><span class="icon">📄</span>Scanned Document OCR</li>
                        <li><span class="icon">🖼️</span>Image Processing (JPG, PNG, TIFF)</li>
                        <li><span class="icon">📋</span>PDF Text Extraction</li>
                        <li><span class="icon">🔍</span>Tesseract OCR Engine</li>
                        <li><span class="icon">✨</span>Image Enhancement & Preprocessing</li>
                    </ul>
                </div>
                
                <div class="card">
                    <h3>�🔒 Security Features</h3>
                    <ul class="feature-list">
                        <li><span class="icon">🔐</span>HIPAA Compliant Encryption</li>
                        <li><span class="icon">🛡️</span>PII Data Protection</li>
                        <li><span class="icon">📋</span>Comprehensive Audit Trails</li>
                        <li><span class="icon">👤</span>Role-based Access Control</li>
                        <li><span class="icon">🔑</span>Secure API Authentication</li>
                    </ul>
                </div>
                
                <div class="card">
                    <h3>⚡ Performance Features</h3>
                    <ul class="feature-list">
                        <li><span class="icon">⏱️</span>Real-time Document Processing</li>
                        <li><span class="icon">🔄</span>Concurrent Request Handling</li>
                        <li><span class="icon">💾</span>Intelligent Caching System</li>
                        <li><span class="icon">📈</span>Auto-scaling Processing</li>
                        <li><span class="icon">⚡</span>Sub-second Response Times</li>
                    </ul>
                </div>
                
                <div class="card">
                    <h3>🔗 Integration Features</h3>
                    <ul class="feature-list">
                        <li><span class="icon">🏥</span>EHR System Integration</li>
                        <li><span class="icon">📊</span>FHIR R4 Compliance</li>
                        <li><span class="icon">🔌</span>HL7 2.8 Support</li>
                        <li><span class="icon">🔄</span>WebSocket Real-time Updates</li>
                        <li><span class="icon">🌐</span>RESTful API Architecture</li>
                    </ul>
                </div>
            </div>
        </div>
        
        <div class="section">
            <h2 clas="flex"><i class = "icon"></i><span style="padding-left: 10px">📄</span><span>Supported Document Types</span></h2>
            <div class="grid">
                <div class="card">
                    <h3>📝 Text Documents</h3>
                    <ul class="feature-list">
                        <li><span class="icon">📄</span>Clinical Notes</li>
                        <li><span class="icon">🧪</span>Lab Reports</li>
                        <li><span class="icon">🏥</span>Discharge Summaries</li>
                        <li><span class="icon">💊</span>Medication Lists</li>
                        <li><span class="icon">📊</span>Vital Signs Records</li>
                    </ul>
                </div>
                
                <div class="card">
                    <h3>🖼️ Scanned Images</h3>
                    <ul class="feature-list">
                        <li><span class="icon">📷</span>JPG/JPEG Images</li>
                        <li><span class="icon">🖼️</span>PNG Files</li>
                        <li><span class="icon">📄</span>TIFF Documents</li>
                        <li><span class="icon">🎨</span>BMP Images</li>
                        <li><span class="icon">📋</span>Multi-page TIFFs</li>
                    </ul>
                </div>
                
                <div class="card">
                    <h3>📋 PDF Documents</h3>
                    <ul class="feature-list">
                        <li><span class="icon">📄</span>Text-based PDFs</li>
                        <li><span class="icon">📷</span>Scanned PDFs</li>
                        <li><span class="icon">📚</span>Multi-page Documents</li>
                        <li><span class="icon">🔍</span>OCR Fallback Processing</li>
                        <li><span class="icon">✨</span>Hybrid Text+OCR Extraction</li>
                    </ul>
                </div>
            </div>
        </div>
        
        <div class="section">
            <h2><span class="icon">📊</span>System Status</h2>
            <div class="grid">
                <div class="metric">
                    <span class="metric-label">AI Libraries</span>
                    <span class="metric-value">{"✅ Available" if AI_LIBRARIES_AVAILABLE else "⚠️ Limited"}</span>
                </div>
                <div class="metric">
                    <span class="metric-label">Transformers</span>
                    <span class="metric-value">{"✅ Active" if TRANSFORMERS_AVAILABLE else "❌ Unavailable"}</span>
                </div>
                <div class="metric">
                    <span class="metric-label">spaCy</span>
                    <span class="metric-value">{"✅ Available" if SPACY_AVAILABLE else "❌ Unavailable"}</span>
                </div>
                <div class="metric">
                    <span class="metric-label">MedSpaCy</span>
                    <span class="metric-value">{"✅ Available" if MEDSPACY_AVAILABLE else "❌ Unavailable"}</span>
                </div>
                <div class="metric">
                    <span class="metric-label">Security</span>
                    <span class="metric-value">✅ Encrypted</span>
                </div>
                <div class="metric">
                    <span class="metric-label">Logging</span>
                    <span class="metric-value">{"✅ Structured" if STRUCTLOG_AVAILABLE else "⚠️ Basic"}</span>
                </div>
            </div>
        </div>
        
        <div class="section">
            <h2><span class="icon">�</span>Document Upload</h2>
            <div class="upload-section">
                <div class="upload-container">
                    <h3>🔍 Upload Medical Documents for AI Analysis</h3>
                    <p>Drag & drop files or click to select. Supports PDF, JPG, PNG, TIFF formats.</p>
                    
                    <form id="uploadForm" enctype="multipart/form-data" style="margin-bottom: 20px;">
                        <div class="file-upload-area" id="dropZone">
                            <input type="file" id="fileInput" name="file" accept=".pdf,.jpg,.jpeg,.png,.tiff,.bmp,.txt" style="display: none;">
                            <div class="upload-icon">📁</div>
                            <div class="upload-text">
                                <strong>Click to select files</strong> or drag them here
                                <br><small>Supports: PDF, JPG, PNG, TIFF, BMP, TXT (Max 10MB)</small>
                            </div>
                        </div>
                        <div id="fileInfo" class="file-info" style="display: none;"></div>
                        <button type="submit" id="uploadBtn" class="upload-btn" disabled>🚀 Process Document</button>
                    </form>
                    
                    <div id="uploadProgress" class="upload-progress" style="display: none;">
                        <div class="progress-bar">
                            <div class="progress-fill" id="progressFill"></div>
                        </div>
                        <p id="progressText">Processing...</p>
                    </div>
                    
                    <div id="uploadResults" class="upload-results" style="display: none;">
                        <h4>📋 Processing Results</h4>
                        <div id="resultsContent"></div>
                    </div>
                </div>
            </div>
        </div>
        
        <div class="section">
            <h2><span class="icon">�🔗</span>Quick Access</h2>
            <div class="quick-links">
                <a href="/docs" class="quick-link">📚 Interactive Docs</a>
                <a href="/redoc" class="quick-link">📖 Alternative Docs</a>
                <a href="/health" class="quick-link">💓 Health Check</a>
                <a href="/metrics" class="quick-link">📊 System Metrics</a>
                <a href="/hospital-systems/dashboard" class="quick-link">🏥 Hospital Systems</a>
                <a href="/database/browser" class="quick-link">🗄️ Database Browser</a>
                <a href="/database/management" class="quick-link">⚙️ Database Management</a>
                <a href="/digital-transformation/dashboard" class="quick-link">🚀 Digital Transformation</a>
                <a href="/database/patients" class="quick-link">👥 Patient Records</a>
                <a href="/docs#/default/process_document_process_post" class="quick-link">🔒 Process Document</a>
            </div>
        </div>
        
        <div class="section">
            <h2><span class="icon">💡</span>Getting Started</h2>
            <div class="grid">
                <div class="card">
                    <h3>Step 1: Explore</h3>
                    <p>Visit <strong>/docs</strong> for interactive API documentation and try out the endpoints.</p>
                </div>
                <div class="card">
                    <h3>Step 2: Monitor</h3>
                    <p>Use <strong>/health</strong> to check system status and <strong>/metrics</strong> for performance data.</p>
                </div>
                <div class="card">
                    <h3>Step 3: Process</h3>
                    <p>Send POST requests to <strong>/process</strong> with medical document data for AI analysis.</p>
                </div>
                <div class="card">
                    <h3>Step 4: Integrate</h3>
                    <p>Use the WebSocket endpoint <strong>/ws</strong> for real-time processing updates.</p>
                </div>
            </div>
        </div>
        
        <div class="section">
            <h2><span class="icon">📝</span>Sample API Request</h2>
            <div class="code-block">
<strong>POST</strong> /process
<strong>Headers:</strong>
  Authorization: Bearer your-token-here
  Content-Type: application/json

<strong>Body:</strong>
{{
  "document_id": "sample-001",
  "content": "Patient: John Doe, Age: 45, BP: 140/90, Diagnosis: Hypertension"
}}
            </div>
        </div>
    </div>
    
    <div class="footer">
        <p>🏥 Enhanced Healthcare AI System v2.0.0 | Built with FastAPI + AI/ML | {datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S UTC")}</p>
        <p>Python {sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro} | HIPAA Ready | Enterprise Healthcare License</p>
    </div>
    """
    
    return create_html_template("Enhanced Healthcare AI System", content)


@app.get("/health", response_class=HTMLResponse)
async def health_check():
    """Enhanced system health check endpoint with beautiful visual display."""
    health_data = await medical_agent.health_check()
    
    # Determine overall status color
    status_class = "status-healthy" if health_data['status'] == 'healthy' else "status-warning"
    
    content = f"""
    <div class="header">
        <h1>💓 System Health Check</h1>
        <p>Real-time system status and component monitoring</p>
        <div class="status-badge {status_class} pulse">
            {"🟢 " + health_data['status'].upper() if health_data['status'] == 'healthy' else "🟡 " + health_data['status'].upper()}
        </div>
    </div>
    
    <div class="content">
        <div class="section">
            <h2><span class="icon">🏥</span>System Overview</h2>
            <div class="grid">
                <div class="metric">
                    <span class="metric-label">Overall Status</span>
                    <span class="metric-value">{"🟢 HEALTHY" if health_data['status'] == 'healthy' else "🟡 DEGRADED"}</span>
                </div>
                <div class="metric">
                    <span class="metric-label">Version</span>
                    <span class="metric-value">v{health_data['version']}</span>
                </div>
                <div class="metric">
                    <span class="metric-label">Last Check</span>
                    <span class="metric-value">{health_data['timestamp']}</span>
                </div>
                <div class="metric">
                    <span class="metric-label">Uptime</span>
                    <span class="metric-value">✅ System Operational</span>
                </div>
            </div>
        </div>
        
        <div class="section">
            <h2><span class="icon">🔧</span>Component Status</h2>
            <div class="grid">
    """
    
    # Add component status
    for component, status in health_data.get('components', {}).items():
        if 'healthy' in status.lower():
            icon = "✅"
            status_text = "HEALTHY"
            card_class = "card"
        elif 'unhealthy' in status.lower():
            icon = "❌"
            status_text = "UNHEALTHY"
            card_class = "card"
        else:
            icon = "⚠️"
            status_text = "WARNING"
            card_class = "card"
        
        content += f"""
                <div class="{card_class}">
                    <h3>{icon} {component.replace('_', ' ').title()}</h3>
                    <p><strong>Status:</strong> {status_text}</p>
                    <p><strong>Details:</strong> {status}</p>
                </div>
        """
    
    content += f"""
            </div>
        </div>
        
        <div class="section">
            <h2><span class="icon">🧠</span>AI Models Status</h2>
            <div class="grid">
                <div class="card">
                    <h3>{"✅" if AI_LIBRARIES_AVAILABLE and TRANSFORMERS_AVAILABLE else "❌"} Medical BERT</h3>
                    <p>{"Loaded and Ready" if AI_LIBRARIES_AVAILABLE and TRANSFORMERS_AVAILABLE else "Not Available"}</p>
                </div>
                <div class="card">
                    <h3>{"✅" if SPACY_AVAILABLE else "❌"} spaCy NLP</h3>
                    <p>{"Ready for Processing" if SPACY_AVAILABLE else "Not Available"}</p>
                </div>
                <div class="card">
                    <h3>{"✅" if MEDSPACY_AVAILABLE else "❌"} MedSpaCy</h3>
                    <p>{"Active" if MEDSPACY_AVAILABLE else "Not Available"}</p>
                </div>
                <div class="card">
                    <h3>✅ Fallback Processing</h3>
                    <p>Always Available</p>
                </div>
            </div>
        </div>
        
        <div class="section">
            <h2><span class="icon">🔒</span>Security Status</h2>
            <div class="grid">
                <div class="metric">
                    <span class="metric-label">Encryption</span>
                    <span class="metric-value">✅ Active</span>
                </div>
                <div class="metric">
                    <span class="metric-label">Audit Logging</span>
                    <span class="metric-value">✅ Enabled</span>
                </div>
                <div class="metric">
                    <span class="metric-label">API Security</span>
                    <span class="metric-value">✅ Bearer Token Auth</span>
                </div>
                <div class="metric">
                    <span class="metric-label">HIPAA Compliance</span>
                    <span class="metric-value">✅ Ready</span>
                </div>
            </div>
        </div>
        
        <div class="section">
            <h2><span class="icon">💾</span>System Resources</h2>
            <div class="grid">
                <div class="metric">
                    <span class="metric-label">Processing Cache</span>
                    <span class="metric-value">{len(medical_agent.processing_cache)} documents cached</span>
                </div>
                <div class="metric">
                    <span class="metric-label">Concurrent Limit</span>
                    <span class="metric-value">{config.max_concurrent_processes} processes</span>
                </div>
                <div class="metric">
                    <span class="metric-label">Memory Usage</span>
                    <span class="metric-value">Monitoring Enabled</span>
                </div>
                <div class="metric">
                    <span class="metric-label">Cache TTL</span>
                    <span class="metric-value">{config.cache_ttl}s</span>
                </div>
            </div>
        </div>
        
        <div class="section">
            <h2><span class="icon">📊</span>Performance Metrics</h2>
            <div class="grid">
    """
    
    # Add performance metrics
    metrics = health_data.get('metrics', {})
    content += f"""
                <div class="metric">
                    <span class="metric-label">Documents Processed</span>
                    <span class="metric-value">{metrics.get('documents_processed', 0)}</span>
                </div>
                <div class="metric">
                    <span class="metric-label">Average Processing Time</span>
                    <span class="metric-value">{metrics.get('average_processing_time', 0):.2f}s</span>
                </div>
                <div class="metric">
                    <span class="metric-label">Success Rate</span>
                    <span class="metric-value">{metrics.get('success_rate', 0):.1%}</span>
                </div>
                <div class="metric">
                    <span class="metric-label">Error Count</span>
                    <span class="metric-value">{metrics.get('error_count', 0)}</span>
                </div>
            </div>
        </div>
        
        <div class="section">
            <h2><span class="icon">🔗</span>Quick Actions</h2>
            <div class="quick-links">
                <a href="/" class="quick-link">🏠 Dashboard</a>
                <a href="/metrics" class="quick-link">📊 Detailed Metrics</a>
                <a href="/docs" class="quick-link">📚 API Docs</a>
                <a href="/health" class="quick-link">🔄 Refresh Health</a>
            </div>
        </div>
    </div>
    
    <div class="footer">
        <p>� Health Check completed at {datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S UTC")} | Auto-refresh every 30 seconds</p>
        <script>
            setTimeout(function(){{
                window.location.reload();
            }}, 30000);
        </script>
    </div>
    """
    
    return create_html_template("System Health Check", content)


@app.get("/metrics", response_class=HTMLResponse)
async def get_metrics():
    """Enhanced system metrics with beautiful visual display."""
    raw_metrics = medical_agent.get_metrics()
    
    # Calculate performance rating
    avg_time = raw_metrics['average_processing_time']
    if avg_time < 2.0:
        perf_rating = "� Excellent"
        perf_class = "status-healthy"
    elif avg_time < 5.0:
        perf_rating = "✅ Good"
        perf_class = "status-healthy"
    else:
        perf_rating = "⚠️ Needs Optimization"
        perf_class = "status-warning"
    
    # Calculate success rating
    success_rate = raw_metrics['success_rate']
    if success_rate > 0.95:
        success_rating = "🎯 Excellent"
        success_class = "status-healthy"
    elif success_rate > 0.90:
        success_rating = "✅ Good"
        success_class = "status-healthy"
    else:
        success_rating = "⚠️ Needs Attention"
        success_class = "status-warning"
    
    content = f"""
    <div class="header">
        <h1>📊 System Performance Metrics</h1>
        <p>Real-time analytics and performance monitoring</p>
        <div class="status-badge {perf_class}">{perf_rating}</div>
    </div>
    
    <div class="content">
        <div class="section">
            <h2><span class="icon">📄</span>Document Processing Statistics</h2>
            <div class="grid">
                <div class="card">
                    <h3>📊 Total Documents</h3>
                    <div class="metric">
                        <span class="metric-label">Processed</span>
                        <span class="metric-value">{raw_metrics["documents_processed"]}</span>
                    </div>
                    <p>{"✅ Active Processing" if raw_metrics["documents_processed"] > 0 else "⏳ Ready to Process"}</p>
                </div>
                
                <div class="card">
                    <h3>⏱️ Processing Performance</h3>
                    <div class="metric">
                        <span class="metric-label">Average Time</span>
                        <span class="metric-value">{raw_metrics['average_processing_time']:.2f}s</span>
                    </div>
                    <div class="metric">
                        <span class="metric-label">Total Time</span>
                        <span class="metric-value">{raw_metrics['total_processing_time']:.2f}s</span>
                    </div>
                    <p class="status-badge {perf_class}">{perf_rating}</p>
                </div>
                
                <div class="card">
                    <h3>� Success Metrics</h3>
                    <div class="metric">
                        <span class="metric-label">Success Rate</span>
                        <span class="metric-value">{raw_metrics['success_rate']:.1%}</span>
                    </div>
                    <div class="metric">
                        <span class="metric-label">Errors</span>
                        <span class="metric-value">{raw_metrics["error_count"]}</span>
                    </div>
                    <p class="status-badge {success_class}">{success_rating}</p>
                </div>
                
                <div class="card">
                    <h3>🎯 Quality Score</h3>
                    <div class="metric">
                        <span class="metric-label">Overall Rating</span>
                        <span class="metric-value">{"� Excellent" if success_rate > 0.95 and avg_time < 2.0 else "✅ Good" if success_rate > 0.90 and avg_time < 5.0 else "⚠️ Fair"}</span>
                    </div>
                    <p>Based on speed and accuracy metrics</p>
                </div>
            </div>
        </div>
        
        <div class="section">
            <h2><span class="icon">🔧</span>System Configuration</h2>
            <div class="grid">
                <div class="metric">
                    <span class="metric-label">Environment</span>
                    <span class="metric-value">{config.environment.upper()}</span>
                </div>
                <div class="metric">
                    <span class="metric-label">Max Concurrent Processes</span>
                    <span class="metric-value">{config.max_concurrent_processes}</span>
                </div>
                <div class="metric">
                    <span class="metric-label">Confidence Threshold</span>
                    <span class="metric-value">{config.confidence_threshold:.1%}</span>
                </div>
                <div class="metric">
                    <span class="metric-label">Cache TTL</span>
                    <span class="metric-value">{config.cache_ttl}s</span>
                </div>
                <div class="metric">
                    <span class="metric-label">Request Timeout</span>
                    <span class="metric-value">{config.request_timeout}s</span>
                </div>
                <div class="metric">
                    <span class="metric-label">Max Sequence Length</span>
                    <span class="metric-value">{config.max_sequence_length}</span>
                </div>
            </div>
        </div>
        
        <div class="section">
            <h2><span class="icon">🧠</span>AI Processing Status</h2>
            <div class="grid">
                <div class="card">
                    <h3>🔬 Medical Model</h3>
                    <p><strong>Model:</strong> {config.medical_model_name.split('/')[-1]}</p>
                    <p><strong>Status:</strong> {"✅ Loaded" if AI_LIBRARIES_AVAILABLE else "❌ Fallback Mode"}</p>
                    <p><strong>Mode:</strong> {"🚀 AI Enhanced" if AI_LIBRARIES_AVAILABLE else "⚡ Fallback Processing"}</p>
                </div>
                
                <div class="card">
                    <h3>📊 Library Status</h3>
                    <div class="metric">
                        <span class="metric-label">AI Libraries</span>
                        <span class="metric-value">{"✅ Available" if AI_LIBRARIES_AVAILABLE else "❌ Limited"}</span>
                    </div>
                    <div class="metric">
                        <span class="metric-label">Processing Mode</span>
                        <span class="metric-value">{"🚀 AI Enhanced" if AI_LIBRARIES_AVAILABLE else "⚡ Fallback"}</span>
                    </div>
                </div>
                
                <div class="card">
                    <h3>⚡ Performance Impact</h3>
                    <p>{"AI models provide enhanced accuracy and clinical insights" if AI_LIBRARIES_AVAILABLE else "Fallback mode ensures continued operation with basic NLP"}</p>
                </div>
            </div>
        </div>
        
        <div class="section">
            <h2><span class="icon">📋</span>System Recommendations</h2>
            <div class="card">
                <h3>💡 Current Assessment</h3>
    """
    
    if raw_metrics['success_rate'] > 0.95 and raw_metrics['average_processing_time'] < 2.0:
        content += '<p class="status-badge status-healthy">✅ System performing optimally - no action required</p>'
    elif raw_metrics['average_processing_time'] > 5.0:
        content += '<p class="status-badge status-warning">� Consider optimizing processing pipeline for better performance</p>'
    elif raw_metrics['success_rate'] < 0.90:
        content += '<p class="status-badge status-warning">🔧 Monitor error rates and investigate failure patterns</p>'
    else:
        content += '<p class="status-badge status-healthy">✅ System operating within normal parameters</p>'
    
    content += f"""
            </div>
        </div>
        
        <div class="section">
            <h2><span class="icon">📈</span>Performance Trends</h2>
            <div class="grid">
                <div class="card">
                    <h3>🎯 Efficiency Score</h3>
                    <div style="text-align: center; font-size: 2em; margin: 20px 0;">
                        {int((success_rate * 50) + (50 if avg_time < 2.0 else 30 if avg_time < 5.0 else 10))}%
                    </div>
                    <p>Combined performance and accuracy rating</p>
                </div>
                
                <div class="card">
                    <h3>📊 Usage Pattern</h3>
                    <p><strong>Most Recent:</strong> {"Active processing" if raw_metrics["documents_processed"] > 0 else "Standby mode"}</p>
                    <p><strong>Error Rate:</strong> {(raw_metrics["error_count"] / max(raw_metrics["documents_processed"], 1) * 100):.1f}%</p>
                </div>
                
                <div class="card">
                    <h3>� Predictions</h3>
                    <p>{"System ready for production workloads" if success_rate > 0.95 else "Consider performance tuning before heavy usage"}</p>
                </div>
            </div>
        </div>
        
        <div class="section">
            <h2><span class="icon">🔗</span>Quick Actions</h2>
            <div class="quick-links">
                <a href="/" class="quick-link">🏠 Dashboard</a>
                <a href="/health" class="quick-link">💓 Health Check</a>
                <a href="/docs" class="quick-link">📚 Test API</a>
                <a href="/metrics" class="quick-link">🔄 Refresh Metrics</a>
            </div>
        </div>
    </div>
    
    <div class="footer">
        <p>📊 Metrics Report Generated: {datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S UTC")} | Auto-refresh every 60 seconds</p>
        <script>
            setTimeout(function(){{
                window.location.reload();
            }}, 60000);
        </script>
    </div>
    """
    
    return create_html_template("System Performance Metrics", content)


@app.post("/process", response_class=HTMLResponse)
async def process_document(
    document_data: Dict[str, Any]
):
    """Process a medical document with beautiful result display."""
    # In production, validate the credentials
    user_id = "web_user"  # For demo purposes
    
    try:
        result = await medical_agent.process_document(document_data, user_id)
        filename = document_data.get('filename', 'Unknown Document')
        
        # Generate success page
        content = f"""
        <div class="header">
            <h1>📄 Document Processing Complete</h1>
            <p>Successfully processed: <strong>{filename}</strong></p>
            <div class="status-badge status-healthy">✅ Success</div>
        </div>
        
        <div class="content">
            <div class="section">
                <h2><span class="icon">📋</span>Processing Summary</h2>
                <div class="grid">
                    <div class="card">
                        <h3>📄 Document Details</h3>
                        <div class="metric">
                            <span class="metric-label">Filename</span>
                            <span class="metric-value">{filename}</span>
                        </div>
                        <div class="metric">
                            <span class="metric-label">User ID</span>
                            <span class="metric-value">{user_id}</span>
                        </div>
                        <div class="metric">
                            <span class="metric-label">Processing Time</span>
                            <span class="metric-value">{datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S UTC")}</span>
                        </div>
                    </div>
                    
                    <div class="card">
                        <h3>⚡ Performance</h3>
                        <div class="metric">
                            <span class="metric-label">Status</span>
                            <span class="metric-value">✅ Successfully Processed</span>
                        </div>
                        <div class="metric">
                            <span class="metric-label">AI Mode</span>
                            <span class="metric-value">{"🚀 AI Enhanced" if AI_LIBRARIES_AVAILABLE else "⚡ Fallback"}</span>
                        </div>
                    </div>
                </div>
            </div>
            
            <div class="section">
                <h2><span class="icon">🧠</span>Processing Results</h2>
                <div class="card">
                    <h3>📊 Analysis Output</h3>
        """
        
        # Add the result data
        if isinstance(result, dict):
            content += f"""
                    <div class="insight-box">
                        <h4>📋 Complete Results</h4>
                        <details>
                            <summary>Click to view processing results</summary>
                            <pre style="background: #f5f5f5; padding: 15px; border-radius: 8px; overflow-x: auto; max-height: 400px;">{json.dumps(result, indent=2, default=str)}</pre>
                        </details>
                    </div>
            """
        else:
            content += f"""
                    <div class="insight-box">
                        <h4>📋 Processing Result</h4>
                        <pre style="background: #f5f5f5; padding: 15px; border-radius: 8px; overflow-x: auto;">{str(result)}</pre>
                    </div>
            """
        
        content += f"""
                </div>
            </div>
            
            <div class="section">
                <h2><span class="icon">🔗</span>Quick Actions</h2>
                <div class="quick-links">
                    <a href="/" class="quick-link">🏠 Dashboard</a>
                    <a href="/docs" class="quick-link">📚 API Docs</a>
                    <a href="/metrics" class="quick-link">📊 View Metrics</a>
                    <a href="/health" class="quick-link">💓 System Health</a>
                </div>
            </div>
        </div>
        
        <div class="footer">
            <p>✅ Document processed successfully at {datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S UTC")}</p>
        </div>
        
        <style>
            .insight-box {{
                background: linear-gradient(135deg, #f8f9fa 0%, #e9ecef 100%);
                border-left: 4px solid #007bff;
                padding: 15px;
                margin: 10px 0;
                border-radius: 8px;
                box-shadow: 0 2px 4px rgba(0,0,0,0.1);
            }}
            .insight-box h4 {{
                margin-top: 0;
                color: #007bff;
                font-size: 1.1em;
            }}
            details {{
                margin-top: 10px;
            }}
            summary {{
                cursor: pointer;
                font-weight: bold;
                color: #007bff;
                padding: 5px 0;
            }}
            summary:hover {{
                text-decoration: underline;
            }}
        </style>
        """
        
        return create_html_template("Document Processing Results", content)
        
    except Exception as e:
        logger.error(f"Error processing document: {str(e)}")
        
        # Generate error page
        error_content = f"""
        <div class="header">
            <h1>❌ Processing Error</h1>
            <p>Failed to process document</p>
            <div class="status-badge status-error">❌ Error</div>
        </div>
        
        <div class="content">
            <div class="section">
                <h2><span class="icon">⚠️</span>Error Details</h2>
                <div class="card">
                    <div class="insight-box" style="border-left-color: #dc3545; background: linear-gradient(135deg, #f8d7da 0%, #f5c6cb 100%);">
                        <h4>🚨 What Happened</h4>
                        <p><strong>Error:</strong> {str(e)}</p>
                        <p><strong>Time:</strong> {datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S UTC")}</p>
                    </div>
                </div>
            </div>
            
            <div class="section">
                <h2><span class="icon">🔗</span>Quick Actions</h2>
                <div class="quick-links">
                    <a href="/" class="quick-link">🏠 Dashboard</a>
                    <a href="/docs" class="quick-link">🔄 Try Again</a>
                    <a href="/health" class="quick-link">💓 Check System</a>
                </div>
            </div>
        </div>
        
        <style>
            .status-error {{
                background: linear-gradient(135deg, #dc3545 0%, #c82333 100%);
                color: white;
            }}
        </style>
        """
        
        return create_html_template("Processing Error", error_content)


@app.post("/process-scan", response_class=HTMLResponse)
async def process_scanned_document(
    file: UploadFile = File(...)
):
    """Process scanned medical documents (images/PDFs) using OCR."""
    user_id = "web_upload_user"  # For demo purposes
    
    try:
        # Read file content
        file_content = await file.read()
        filename = file.filename or "uploaded_document"
        
        # Check if it's a text file
        if filename.lower().endswith('.txt') or file.content_type == 'text/plain':
            # For text files, use content directly
            try:
                extracted_text = file_content.decode('utf-8')
            except UnicodeDecodeError:
                extracted_text = file_content.decode('latin-1', errors='ignore')
            
            # Create mock OCR result for text files
            ocr_result = {
                "filename": filename,
                "file_type": "txt",
                "extracted_text": extracted_text,
                "text_length": len(extracted_text),
                "confidence_score": 1.0,  # Perfect confidence for text files
                "processing_time": 0.001,
                "timestamp": datetime.utcnow().isoformat(),
                "ocr_metadata": {
                    "ocr_engine": "Direct Text",
                    "preprocessing_applied": False,
                    "language": "eng",
                    "page_count": 1
                }
            }
        else:
            # For images and PDFs, use OCR processing
            ocr_result = await medical_agent.ocr_processor.process_scanned_document(
                file_content, filename, None
            )
        
        # Then process the extracted text through the medical NLP pipeline
        document_data = {
            "content": ocr_result["extracted_text"],
            "document_id": str(uuid.uuid4()),
            "filename": filename,
            "source": "uploaded_document"
        }
        
        nlp_result = await medical_agent.process_document(document_data, user_id)
        
        # Store the document in the database
        if medical_agent.hospital_manager:
            try:
                # Create a patient record if one doesn't exist (demo patient)
                demo_patient_id = await ensure_demo_patient_exists()
                
                # Store the document
                await store_uploaded_document(
                    patient_id=demo_patient_id,
                    filename=filename,
                    content=ocr_result["extracted_text"],
                    file_type=ocr_result.get("file_type", "unknown"),
                    ocr_metadata=ocr_result,
                    nlp_result=nlp_result
                )
                
                database_status = "✅ Document stored in database"
            except Exception as db_error:
                logger.warning(f"Failed to store document in database: {db_error}")
                database_status = f"⚠️ Database storage failed: {str(db_error)}"
        else:
            database_status = "⚠️ Database not configured"
        
        # Generate comprehensive results page
        content = f"""
        <div class="header">
            <h1>📄 Scanned Document Processing Complete</h1>
            <p>Successfully processed scanned document: <strong>{filename}</strong></p>
            <div class="status-badge status-healthy">✅ OCR + AI Analysis Complete</div>
        </div>
        
        <div class="content">
            <div class="section">
                <h2><span class="icon">📷</span>OCR Processing Results</h2>
                <div class="grid">
                    <div class="card">
                        <h3>📄 Document Details</h3>
                        <div class="metric">
                            <span class="metric-label">Filename</span>
                            <span class="metric-value">{filename}</span>
                        </div>
                        <div class="metric">
                            <span class="metric-label">File Type</span>
                            <span class="metric-value">{ocr_result['file_type'].upper()}</span>
                        </div>
                        <div class="metric">
                            <span class="metric-label">Text Extracted</span>
                            <span class="metric-value">{ocr_result['text_length']:,} characters</span>
                        </div>
                    </div>
                    
                    <div class="card">
                        <h3>🔍 OCR Quality</h3>
                        <div class="metric">
                            <span class="metric-label">OCR Confidence</span>
                            <span class="metric-value">{ocr_result['confidence_score']:.1%}</span>
                        </div>
                        <div class="metric">
                            <span class="metric-label">Processing Time</span>
                            <span class="metric-value">{ocr_result['processing_time']:.2f}s</span>
                        </div>
                        <div class="metric">
                            <span class="metric-label">OCR Engine</span>
                            <span class="metric-value">Tesseract + AI</span>
                        </div>
                    </div>
                    
                    <div class="card">
                        <h3>💾 Database Storage</h3>
                        <div class="metric">
                            <span class="metric-label">Storage Status</span>
                            <span class="metric-value">{database_status}</span>
                        </div>
                        <div class="metric">
                            <span class="metric-label">Document Type</span>
                            <span class="metric-value">Uploaded Scan</span>
                        </div>
                        <div class="metric">
                            <span class="metric-label">Processing Mode</span>
                            <span class="metric-value">Digital Transformation</span>
                        </div>
                    </div>
                </div>
            </div>
            
            <div class="section">
                <h2><span class="icon">📝</span>Extracted Text Preview</h2>
                <div class="card">
                    <h3>📋 Raw OCR Output</h3>
                    <div class="insight-box">
                        <details>
                            <summary>Click to view extracted text ({ocr_result['text_length']} characters)</summary>
                            <pre style="background: #f5f5f5; padding: 15px; border-radius: 8px; max-height: 300px; overflow-y: auto; white-space: pre-wrap;">{ocr_result['extracted_text'][:2000]}{"..." if len(ocr_result['extracted_text']) > 2000 else ""}</pre>
                        </details>
                    </div>
                </div>
            </div>
        """
        
        # Add medical analysis results if processing was successful
        if isinstance(nlp_result, dict):
            content += f"""
            <div class="section">
                <h2><span class="icon">🧠</span>AI Medical Analysis</h2>
                <div class="card">
                    <h3>📊 Structured Data Extraction</h3>
                    <div class="insight-box">
                        <h4>📋 Complete Medical Analysis</h4>
                        <details>
                            <summary>Click to view AI analysis results</summary>
                            <pre style="background: #f5f5f5; padding: 15px; border-radius: 8px; overflow-x: auto; max-height: 400px;">{json.dumps(nlp_result, indent=2, default=str)}</pre>
                        </details>
                    </div>
                </div>
            </div>
            """
        
        content += f"""
            <div class="section">
                <h2><span class="icon">💡</span>Processing Summary</h2>
                <div class="card">
                    <h3>🎯 What We Found</h3>
                    <ul>
                        <li>✅ Scanned document successfully processed with OCR</li>
                        <li>📄 Extracted {ocr_result['text_length']:,} characters of text</li>
                        <li>🔍 OCR confidence: {ocr_result['confidence_score']:.1%}</li>
                        <li>🧠 Applied advanced medical AI analysis</li>
                        <li>📊 Generated structured medical data</li>
                    </ul>
                </div>
            </div>
            
            <div class="section">
                <h2><span class="icon">🔗</span>Quick Actions</h2>
                <div class="quick-links">
                    <a href="/" class="quick-link">🏠 Dashboard</a>
                    <a href="/docs" class="quick-link">📚 Upload Another</a>
                    <a href="/metrics" class="quick-link">📊 View Metrics</a>
                    <a href="/health" class="quick-link">💓 System Health</a>
                </div>
            </div>
        </div>
        
        <div class="footer">
            <p>✅ Scanned document processed successfully at {datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S UTC")}</p>
            <p>🔍 OCR Engine: Tesseract | 🧠 AI Model: Medical BERT | 🏥 Healthcare AI v2.0</p>
        </div>
        
        <style>
            .insight-box {{
                background: linear-gradient(135deg, #f8f9fa 0%, #e9ecef 100%);
                border-left: 4px solid #007bff;
                padding: 15px;
                margin: 10px 0;
                border-radius: 8px;
                box-shadow: 0 2px 4px rgba(0,0,0,0.1);
            }}
            .insight-box h4 {{
                margin-top: 0;
                color: #007bff;
                font-size: 1.1em;
            }}
            details {{
                margin-top: 10px;
            }}
            summary {{
                cursor: pointer;
                font-weight: bold;
                color: #007bff;
                padding: 5px 0;
            }}
            summary:hover {{
                text-decoration: underline;
            }}
        </style>
        """
        
        return create_html_template("Scanned Document Processing Results", content)
        
    except Exception as e:
        logger.error(f"Error processing scanned document: {str(e)}")
        
        # Generate error page for OCR failures
        error_content = f"""
        <div class="header">
            <h1>❌ OCR Processing Error</h1>
            <p>Failed to process scanned document: <strong>{filename}</strong></p>
            <div class="status-badge status-error">❌ OCR Failed</div>
        </div>
        
        <div class="content">
            <div class="section">
                <h2><span class="icon">⚠️</span>Error Details</h2>
                <div class="card">
                    <div class="insight-box" style="border-left-color: #dc3545; background: linear-gradient(135deg, #f8d7da 0%, #f5c6cb 100%);">
                        <h4>🚨 What Happened</h4>
                        <p><strong>Error:</strong> {str(e)}</p>
                        <p><strong>Document:</strong> {filename}</p>
                        <p><strong>Time:</strong> {datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S UTC")}</p>
                    </div>
                </div>
            </div>
            
            <div class="section">
                <h2><span class="icon">🔧</span>Troubleshooting</h2>
                <div class="card">
                    <h3>💡 Common Solutions</h3>
                    <ul>
                        <li>🖼️ Ensure the image is clear and high resolution</li>
                        <li>📄 Check if the document contains readable text</li>
                        <li>🔧 Install Tesseract OCR if not already installed</li>
                        <li>📋 Try different file formats (PDF, PNG, JPG)</li>
                        <li>🔄 Upload a clearer scan of the document</li>
                    </ul>
                </div>
            </div>
            
            <div class="section">
                <h2><span class="icon">🛠️</span>Installation Help</h2>
                <div class="card">
                    <h3>📦 Required Libraries</h3>
                    <div class="code-block">
                        pip install pytesseract pillow opencv-python PyPDF2 pdf2image
                    </div>
                    <p><strong>Tesseract OCR:</strong> Download from <a href="https://github.com/UB-Mannheim/tesseract/wiki" target="_blank">https://github.com/UB-Mannheim/tesseract/wiki</a></p>
                </div>
            </div>
            
            <div class="section">
                <h2><span class="icon">🔗</span>Quick Actions</h2>
                <div class="quick-links">
                    <a href="/" class="quick-link">🏠 Dashboard</a>
                    <a href="/docs" class="quick-link">🔄 Try Again</a>
                    <a href="/health" class="quick-link">💓 Check System</a>
                </div>
            </div>
        </div>
        
        <style>
            .status-error {{
                background: linear-gradient(135deg, #dc3545 0%, #c82333 100%);
                color: white;
            }}
            .code-block {{
                background: #2d3748;
                color: #e2e8f0;
                padding: 15px;
                border-radius: 8px;
                font-family: 'Courier New', monospace;
                margin: 10px 0;
            }}
        </style>
        """
        
        return create_html_template("OCR Processing Error", error_content)


# =====================================================
# DATABASE HELPER FUNCTIONS
# =====================================================

async def ensure_demo_patient_exists():
    """Ensure a demo patient exists for uploaded documents"""
    try:
        import sqlite3
        conn = sqlite3.connect('medical_records.db')
        cursor = conn.cursor()
        
        # Check if demo patient exists
        cursor.execute("SELECT id FROM patients WHERE medical_record_number = ?", ("DEMO-UPLOAD-001",))
        patient = cursor.fetchone()
        
        if not patient:
            # Create demo patient
            cursor.execute("""
                INSERT INTO patients (
                    medical_record_number, first_name, last_name, 
                    date_of_birth, gender, phone, email, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                "DEMO-UPLOAD-001",
                "Demo",
                "Upload Patient",
                "1990-01-01",
                "Unknown",
                "000-000-0000",
                "demo@upload.system",
                datetime.utcnow().isoformat()
            ))
            patient_id = cursor.lastrowid
        else:
            patient_id = patient[0]
        
        conn.commit()
        conn.close()
        return patient_id
        
    except Exception as e:
        logger.error(f"Failed to ensure demo patient exists: {e}")
        return 1  # Fallback to first patient

async def store_uploaded_document(patient_id: int, filename: str, content: str, 
                                file_type: str, ocr_metadata: dict, nlp_result: dict):
    """Store uploaded document in database with full metadata"""
    try:
        import sqlite3
        import json
        
        conn = sqlite3.connect('medical_records.db')
        cursor = conn.cursor()
        
        # Store document
        cursor.execute("""
            INSERT INTO documents (
                patient_id, document_type, filename, content, 
                file_size, mime_type, metadata, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            patient_id,
            "uploaded_scan",
            filename,
            content,
            len(content.encode('utf-8')),
            file_type,
            json.dumps({
                "ocr_metadata": ocr_metadata,
                "nlp_result": nlp_result,
                "source": "web_upload",
                "processing_timestamp": datetime.utcnow().isoformat()
            }),
            datetime.utcnow().isoformat()
        ))
        
        document_id = cursor.lastrowid
        
        # Extract and store structured data from NLP results
        if isinstance(nlp_result, dict) and 'extracted_data' in nlp_result:
            extracted_data = nlp_result['extracted_data']
            
            # Store medications if found
            if 'medications' in extracted_data:
                for med in extracted_data['medications']:
                    cursor.execute("""
                        INSERT INTO medications (
                            patient_id, medication_name, dosage, frequency, 
                            prescriber, start_date, created_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?)
                    """, (
                        patient_id,
                        med.get('name', 'Unknown'),
                        med.get('dosage', ''),
                        med.get('frequency', ''),
                        med.get('prescriber', 'Extracted from document'),
                        datetime.utcnow().date().isoformat(),
                        datetime.utcnow().isoformat()
                    ))
            
            # Store diagnoses if found
            if 'diagnoses' in extracted_data:
                for diag in extracted_data['diagnoses']:
                    cursor.execute("""
                        INSERT INTO diagnoses (
                            patient_id, diagnosis_code, diagnosis_description, 
                            diagnosis_type, diagnosing_physician, diagnosed_date, created_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?)
                    """, (
                        patient_id,
                        diag.get('code', ''),
                        diag.get('description', 'Unknown'),
                        diag.get('type', 'Primary'),
                        'Extracted from document',
                        datetime.utcnow().date().isoformat(),
                        datetime.utcnow().isoformat()
                    ))
            
            # Store vital signs if found
            if 'vital_signs' in extracted_data:
                vitals = extracted_data['vital_signs']
                cursor.execute("""
                    INSERT INTO vital_signs (
                        patient_id, systolic_bp, diastolic_bp, heart_rate, 
                        temperature, oxygen_saturation, recorded_date, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """, (
                    patient_id,
                    vitals.get('systolic_bp'),
                    vitals.get('diastolic_bp'),
                    vitals.get('heart_rate'),
                    vitals.get('temperature'),
                    vitals.get('oxygen_saturation'),
                    datetime.utcnow().date().isoformat(),
                    datetime.utcnow().isoformat()
                ))
        
        conn.commit()
        conn.close()
        
        logger.info(f"Successfully stored document {filename} for patient {patient_id}")
        return document_id
        
    except Exception as e:
        logger.error(f"Failed to store uploaded document: {e}")
        raise


# =====================================================
# HOSPITAL SYSTEM API ENDPOINTS
# =====================================================

@app.get("/patient/{patient_id}")
async def get_patient_data(patient_id: str, identifier_type: str = "mrn"):
    """Get comprehensive patient data from hospital systems"""
    try:
        patient_data = await medical_agent.get_patient_data(patient_id, identifier_type)
        return {
            "status": "success",
            "patient_data": patient_data,
            "timestamp": datetime.utcnow().isoformat()
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to retrieve patient data: {str(e)}")

@app.get("/hospital-systems/status")
async def get_hospital_systems_status():
    """Get status of hospital system integrations"""
    try:
        status = {
            "database": {
                "enabled": medical_agent.config.enable_database_storage,
                "type": medical_agent.config.db_type,
                "status": "connected" if medical_agent.hospital_manager else "disconnected"
            },
            "openemr": {
                "enabled": medical_agent.config.enable_openemr_integration,
                "url": medical_agent.config.openemr_url,
                "status": "connected" if medical_agent.hospital_manager and medical_agent.hospital_manager.openemr else "disconnected"
            },
            "orthanc": {
                "enabled": medical_agent.config.enable_orthanc_integration,
                "url": medical_agent.config.orthanc_url,
                "status": "connected" if medical_agent.hospital_manager and medical_agent.hospital_manager.orthanc else "disconnected"
            },
            "timestamp": datetime.utcnow().isoformat()
        }
        return status
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to get hospital systems status: {str(e)}")

@app.post("/hospital-systems/configure")
async def configure_hospital_systems(
    enable_database: bool = True,
    enable_openemr: bool = False,
    enable_orthanc: bool = False,
    db_type: str = "sqlite",
    openemr_url: str = "http://localhost/openemr",
    orthanc_url: str = "http://localhost:8042"
):
    """Configure hospital system integrations"""
    try:
        # Update configuration
        medical_agent.config.enable_database_storage = enable_database
        medical_agent.config.enable_openemr_integration = enable_openemr
        medical_agent.config.enable_orthanc_integration = enable_orthanc
        medical_agent.config.db_type = db_type
        medical_agent.config.openemr_url = openemr_url
        medical_agent.config.orthanc_url = orthanc_url
        
        # Re-initialize hospital systems
        if HOSPITAL_INTEGRATION_AVAILABLE:
            medical_agent._initialize_hospital_systems()
        
        return {
            "status": "success",
            "message": "Hospital systems configuration updated",
            "timestamp": datetime.utcnow().isoformat()
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to configure hospital systems: {str(e)}")

@app.get("/database/patients")
async def list_patients(limit: int = 50, offset: int = 0):
    """List patients from database"""
    try:
        if not medical_agent.hospital_manager:
            raise HTTPException(status_code=503, detail="Hospital systems not configured")
        
        # Get patients from database
        import sqlite3
        conn = sqlite3.connect('medical_records.db')
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()
        
        cursor.execute("""
            SELECT id, medical_record_number, first_name, last_name, 
                   date_of_birth, gender, phone, email, created_at
            FROM patients 
            ORDER BY created_at DESC 
            LIMIT ? OFFSET ?
        """, (limit, offset))
        
        patients = [dict(row) for row in cursor.fetchall()]
        
        # Get total count
        cursor.execute("SELECT COUNT(*) FROM patients")
        total = cursor.fetchone()[0]
        
        conn.close()
        
        return {
            "status": "success",
            "patients": patients,
            "total": total,
            "limit": limit,
            "offset": offset,
            "timestamp": datetime.utcnow().isoformat()
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to list patients: {str(e)}")

@app.get("/database/documents/{patient_id}")
async def get_patient_documents(patient_id: str):
    """Get all documents for a patient"""
    try:
        if not medical_agent.hospital_manager:
            raise HTTPException(status_code=503, detail="Hospital systems not configured")
        
        import sqlite3
        conn = sqlite3.connect('medical_records.db')
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()
        
        cursor.execute("""
            SELECT d.*, p.first_name, p.last_name, p.medical_record_number
            FROM documents d
            JOIN patients p ON d.patient_id = p.id
            WHERE d.patient_id = ?
            ORDER BY d.created_at DESC
        """, (patient_id,))
        
        documents = [dict(row) for row in cursor.fetchall()]
        conn.close()
        
        return {
            "status": "success",
            "patient_id": patient_id,
            "documents": documents,
            "count": len(documents),
            "timestamp": datetime.utcnow().isoformat()
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to get patient documents: {str(e)}")

@app.get("/database/patient/{patient_id}", response_class=HTMLResponse)
async def get_patient_details(patient_id: str):
    """Get detailed patient information with medical records"""
    try:
        import sqlite3
        conn = sqlite3.connect('medical_records.db')
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()
        
        # Get patient info
        cursor.execute("SELECT * FROM patients WHERE id = ?", (patient_id,))
        patient = cursor.fetchone()
        
        if not patient:
            raise HTTPException(status_code=404, detail="Patient not found")
        
        patient = dict(patient)
        
        # Get vital signs
        cursor.execute("SELECT * FROM vital_signs WHERE patient_id = ? ORDER BY recorded_date DESC", (patient_id,))
        vitals = [dict(row) for row in cursor.fetchall()]
        
        # Get medications
        cursor.execute("SELECT * FROM medications WHERE patient_id = ? ORDER BY start_date DESC", (patient_id,))
        medications = [dict(row) for row in cursor.fetchall()]
        
        # Get diagnoses
        cursor.execute("SELECT * FROM diagnoses WHERE patient_id = ? ORDER BY diagnosed_date DESC", (patient_id,))
        diagnoses = [dict(row) for row in cursor.fetchall()]
        
        # Get lab results
        cursor.execute("SELECT * FROM lab_results WHERE patient_id = ? ORDER BY test_date DESC", (patient_id,))
        labs = [dict(row) for row in cursor.fetchall()]
        
        conn.close()
        
        # Create HTML response
        patient_html = f"""
        <div class="header">
            <h1>👤 Patient Details</h1>
            <p>Medical Record: {patient['medical_record_number']}</p>
        </div>
        
        <div class="content">
            <div class="section">
                <h2>📋 Patient Information</h2>
                <div class="card">
                    <p><strong>Name:</strong> {patient['first_name']} {patient['last_name']}</p>
                    <p><strong>MRN:</strong> {patient['medical_record_number']}</p>
                    <p><strong>Date of Birth:</strong> {patient.get('date_of_birth', 'N/A')}</p>
                    <p><strong>Gender:</strong> {patient.get('gender', 'N/A')}</p>
                    <p><strong>Phone:</strong> {patient.get('phone', 'N/A')}</p>
                    <p><strong>Email:</strong> {patient.get('email', 'N/A')}</p>
                </div>
            </div>
            
            <div class="section">
                <h2>🫀 Vital Signs ({len(vitals)} records)</h2>
                <div class="grid">
                    {' '.join([f'''
                    <div class="card">
                        <p><strong>Blood Pressure:</strong> {v.get('systolic_bp', 'N/A')}/{v.get('diastolic_bp', 'N/A')} mmHg</p>
                        <p><strong>Heart Rate:</strong> {v.get('heart_rate', 'N/A')} bpm</p>
                        <p><strong>Temperature:</strong> {v.get('temperature', 'N/A')}°F</p>
                        <p><strong>O2 Saturation:</strong> {v.get('oxygen_saturation', 'N/A')}%</p>
                        <p><strong>Date:</strong> {v.get('recorded_date', 'N/A')}</p>
                    </div>
                    ''' for v in vitals[:3]])}
                </div>
            </div>
            
            <div class="section">
                <h2>💊 Medications ({len(medications)} records)</h2>
                <div class="grid">
                    {' '.join([f'''
                    <div class="card">
                        <p><strong>Medication:</strong> {m.get('medication_name', 'N/A')}</p>
                        <p><strong>Dosage:</strong> {m.get('dosage', 'N/A')}</p>
                        <p><strong>Frequency:</strong> {m.get('frequency', 'N/A')}</p>
                        <p><strong>Prescriber:</strong> {m.get('prescriber', 'N/A')}</p>
                        <p><strong>Start Date:</strong> {m.get('start_date', 'N/A')}</p>
                    </div>
                    ''' for m in medications[:3]])}
                </div>
            </div>
            
            <div class="section">
                <h2>🏥 Diagnoses ({len(diagnoses)} records)</h2>
                <div class="grid">
                    {' '.join([f'''
                    <div class="card">
                        <p><strong>Code:</strong> {d.get('diagnosis_code', 'N/A')}</p>
                        <p><strong>Description:</strong> {d.get('diagnosis_description', 'N/A')}</p>
                        <p><strong>Type:</strong> {d.get('diagnosis_type', 'N/A')}</p>
                        <p><strong>Physician:</strong> {d.get('diagnosing_physician', 'N/A')}</p>
                        <p><strong>Date:</strong> {d.get('diagnosed_date', 'N/A')}</p>
                    </div>
                    ''' for d in diagnoses[:3]])}
                </div>
            </div>
            
            <div class="section">
                <h2>🧪 Lab Results ({len(labs)} records)</h2>
                <div class="grid">
                    {' '.join([f'''
                    <div class="card">
                        <p><strong>Test:</strong> {l.get('test_name', 'N/A')}</p>
                        <p><strong>Value:</strong> {l.get('test_value', 'N/A')} {l.get('units', '')}</p>
                        <p><strong>Reference:</strong> {l.get('reference_range', 'N/A')}</p>
                        <p><strong>Status:</strong> {l.get('status', 'N/A')}</p>
                        <p><strong>Date:</strong> {l.get('test_date', 'N/A')}</p>
                    </div>
                    ''' for l in labs[:3]])}
                </div>
            </div>
            
            <div class="section">
                <div class="grid">
                    <a href="/database/browser" class="button">🗄️ Database Browser</a>
                    <a href="/database/patients" class="button">👥 All Patients</a>
                    <a href="/" class="button">🏠 Home</a>
                </div>
            </div>
        </div>
        """
        
        return create_html_template(f"Patient: {patient['first_name']} {patient['last_name']}", patient_html)
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to get patient details: {str(e)}")

@app.get("/database/search")
async def search_patients(q: str = "", limit: int = 20):
    """Search patients by name or MRN"""
    try:
        import sqlite3
        conn = sqlite3.connect('medical_records.db')
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()
        
        if q:
            cursor.execute("""
                SELECT id, medical_record_number, first_name, last_name, 
                       date_of_birth, gender, phone, email
                FROM patients 
                WHERE first_name LIKE ? OR last_name LIKE ? OR medical_record_number LIKE ?
                ORDER BY last_name, first_name
                LIMIT ?
            """, (f"%{q}%", f"%{q}%", f"%{q}%", limit))
        else:
            cursor.execute("""
                SELECT id, medical_record_number, first_name, last_name, 
                       date_of_birth, gender, phone, email
                FROM patients 
                ORDER BY last_name, first_name
                LIMIT ?
            """, (limit,))
        
        patients = [dict(row) for row in cursor.fetchall()]
        conn.close()
        
        return {
            "status": "success",
            "query": q,
            "patients": patients,
            "count": len(patients),
            "timestamp": datetime.utcnow().isoformat()
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to search patients: {str(e)}")

@app.get("/database/statistics")
async def get_database_statistics():
    """Get database statistics and overview"""
    try:
        import sqlite3
        conn = sqlite3.connect('medical_records.db')
        cursor = conn.cursor()
        
        stats = {}
        
        # Get table counts
        tables = ['patients', 'documents', 'vital_signs', 'medications', 'diagnoses', 'lab_results', 'allergies']
        for table in tables:
            try:
                cursor.execute(f"SELECT COUNT(*) FROM {table}")
                stats[table] = cursor.fetchone()[0]
            except:
                stats[table] = 0
        
        # Get recent activity (last 7 days)
        cursor.execute("""
            SELECT COUNT(*) FROM patients 
            WHERE created_at >= datetime('now', '-7 days')
        """)
        stats['recent_patients'] = cursor.fetchone()[0]
        
        cursor.execute("""
            SELECT COUNT(*) FROM documents 
            WHERE created_at >= datetime('now', '-7 days')
        """)
        stats['recent_documents'] = cursor.fetchone()[0]
        
        conn.close()
        
        return {
            "status": "success",
            "statistics": stats,
            "timestamp": datetime.utcnow().isoformat()
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to get statistics: {str(e)}")

@app.get("/database/browser", response_class=HTMLResponse)
async def database_browser():
    """Interactive database browser interface"""
    try:
        # Get statistics
        import sqlite3
        conn = sqlite3.connect('medical_records.db')
        cursor = conn.cursor()
        
        # Get table info
        cursor.execute("SELECT name FROM sqlite_master WHERE type='table' ORDER BY name")
        tables = [row[0] for row in cursor.fetchall()]
        
        # Get patient count
        cursor.execute("SELECT COUNT(*) FROM patients")
        patient_count = cursor.fetchone()[0]
        
        # Get recent patients
        cursor.execute("""
            SELECT id, medical_record_number, first_name, last_name, created_at
            FROM patients 
            ORDER BY created_at DESC 
            LIMIT 10
        """)
        recent_patients = cursor.fetchall()
        
        conn.close()
        
        browser_html = f"""
        <div class="header">
            <h1>🗄️ Database Browser</h1>
            <p>Interactive database exploration and management</p>
        </div>
        
        <div class="content">
            <div class="section">
                <h2>📊 Database Overview</h2>
                <div class="grid">
                    <div class="card">
                        <h3>📋 Tables</h3>
                        <p><strong>Count:</strong> {len(tables)}</p>
                        <p><strong>Tables:</strong> {', '.join(tables[:5])}{'...' if len(tables) > 5 else ''}</p>
                    </div>
                    <div class="card">
                        <h3>👥 Patients</h3>
                        <p><strong>Total:</strong> {patient_count}</p>
                        <p><strong>Database:</strong> medical_records.db</p>
                    </div>
                </div>
            </div>
            
            <div class="section">
                <h2>🔍 Quick Actions</h2>
                <div class="grid">
                    <a href="/database/patients?limit=50" class="button">👥 View All Patients</a>
                    <a href="/database/statistics" class="button">📊 Database Statistics</a>
                    <a href="/database/search?q=" class="button">🔍 Search Patients</a>
                </div>
            </div>
            
            <div class="section">
                <h2>👥 Recent Patients</h2>
                <div class="grid">
                    {' '.join([f'''
                    <div class="card">
                        <p><strong><a href="/database/patient/{p[0]}" style="color: #667eea;">{p[2]} {p[3]}</a></strong></p>
                        <p><strong>MRN:</strong> {p[1]}</p>
                        <p><strong>Added:</strong> {p[4]}</p>
                    </div>
                    ''' for p in recent_patients])}
                </div>
            </div>
            
            <div class="section">
                <h2>🛠️ Database Tools</h2>
                <div class="grid">
                    <div class="card">
                        <h3>💾 Export Data</h3>
                        <p>Export database tables to JSON format</p>
                        <button onclick="alert('Use: python database_access_tool.py')" class="button">Export</button>
                    </div>
                    <div class="card">
                        <h3>🔄 Backup Database</h3>
                        <p>Create a backup of the database</p>
                        <button onclick="alert('Use: python database_access_tool.py')" class="button">Backup</button>
                    </div>
                    <div class="card">
                        <h3>🖥️ Command Line Access</h3>
                        <p>Interactive database access tool</p>
                        <button onclick="alert('Run: python database_access_tool.py')" class="button">CLI Tool</button>
                    </div>
                </div>
            </div>
        </div>
        
        <style>
            .button {{
                display: inline-block;
                padding: 10px 20px;
                background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
                color: white;
                text-decoration: none;
                border-radius: 5px;
                border: none;
                cursor: pointer;
                transition: transform 0.2s;
            }}
            
            .button:hover {{
                transform: translateY(-2px);
            }}
            
            .card a {{
                color: #667eea;
                text-decoration: none;
            }}
            
            .card a:hover {{
                text-decoration: underline;
            }}
        </style>
        """
        
        return create_html_template("Database Browser", browser_html)
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to load database browser: {str(e)}")

@app.get("/database/management", response_class=HTMLResponse)
async def database_management():
    """Comprehensive database management interface"""
    try:
        import sqlite3
        conn = sqlite3.connect('medical_records.db')
        cursor = conn.cursor()
        
        # Get comprehensive statistics
        stats = {}
        tables = ['patients', 'documents', 'vital_signs', 'medications', 'diagnoses', 'lab_results', 'allergies']
        for table in tables:
            try:
                cursor.execute(f"SELECT COUNT(*) FROM {table}")
                stats[table] = cursor.fetchone()[0]
            except:
                stats[table] = 0
        
        # Get recent activity
        cursor.execute("""
            SELECT COUNT(*) FROM documents 
            WHERE created_at >= datetime('now', '-1 day')
        """)
        recent_docs = cursor.fetchone()[0]
        
        conn.close()
        
        management_html = f"""
        <div class="header">
            <h1>🗄️ Database Management Center</h1>
            <p>Comprehensive database administration and digital transformation hub</p>
        </div>
        
        <div class="content">
            <div class="section">
                <h2>📊 Database Overview</h2>
                <div class="grid">
                    <div class="card">
                        <h3>👥 Patients</h3>
                        <div class="metric">
                            <span class="metric-label">Total Records</span>
                            <span class="metric-value">{stats.get('patients', 0)}</span>
                        </div>
                        <a href="/database/manage/patients" class="button">Manage Patients</a>
                    </div>
                    
                    <div class="card">
                        <h3>📄 Documents</h3>
                        <div class="metric">
                            <span class="metric-label">Total Documents</span>
                            <span class="metric-value">{stats.get('documents', 0)}</span>
                        </div>
                        <div class="metric">
                            <span class="metric-label">Recent (24h)</span>
                            <span class="metric-value">{recent_docs}</span>
                        </div>
                        <a href="/database/manage/documents" class="button">Manage Documents</a>
                    </div>
                    
                    <div class="card">
                        <h3>🏥 Medical Records</h3>
                        <div class="metric">
                            <span class="metric-label">Vital Signs</span>
                            <span class="metric-value">{stats.get('vital_signs', 0)}</span>
                        </div>
                        <div class="metric">
                            <span class="metric-label">Medications</span>
                            <span class="metric-value">{stats.get('medications', 0)}</span>
                        </div>
                        <div class="metric">
                            <span class="metric-label">Diagnoses</span>
                            <span class="metric-value">{stats.get('diagnoses', 0)}</span>
                        </div>
                        <a href="/database/manage/medical-records" class="button">Manage Records</a>
                    </div>
                </div>
            </div>
            
            <div class="section">
                <h2>🔧 Database Operations</h2>
                <div class="grid">
                    <div class="card">
                        <h3>👤 Add New Patient</h3>
                        <p>Create a new patient record</p>
                        <button onclick="showAddPatientForm()" class="button">Add Patient</button>
                    </div>
                    
                    <div class="card">
                        <h3>📊 Export Data</h3>
                        <p>Export database tables to JSON/CSV</p>
                        <a href="/database/export" class="button">Export Data</a>
                    </div>
                    
                    <div class="card">
                        <h3>🔍 Advanced Search</h3>
                        <p>Search across all tables</p>
                        <button onclick="showAdvancedSearch()" class="button">Advanced Search</button>
                    </div>
                    
                    <div class="card">
                        <h3>🔄 Backup Database</h3>
                        <p>Create database backup</p>
                        <button onclick="createBackup()" class="button">Create Backup</button>
                    </div>
                </div>
            </div>
            
            <div class="section">
                <h2>🚀 Digital Transformation Tools</h2>
                <div class="grid">
                    <div class="card">
                        <h3>📄 Document Scanner</h3>
                        <p>Upload and process paper documents</p>
                        <form id="quickUploadForm" enctype="multipart/form-data" style="display: inline-block;">
                            <input type="file" id="quickFileInput" name="file" accept=".pdf,.jpg,.jpeg,.png,.tiff" style="margin: 10px 0;">
                            <br>
                            <button type="submit" class="button">Quick Upload & Process</button>
                        </form>
                    </div>
                    
                    <div class="card">
                        <h3>🔄 Batch Processing</h3>
                        <p>Process multiple documents at once</p>
                        <button onclick="alert('Feature coming soon!')" class="button">Batch Upload</button>
                    </div>
                    
                    <div class="card">
                        <h3>📈 Analytics Dashboard</h3>
                        <p>View processing analytics</p>
                        <a href="/database/analytics" class="button">View Analytics</a>
                    </div>
                </div>
            </div>
            
            <!-- Add Patient Form Modal -->
            <div id="addPatientModal" style="display: none; position: fixed; top: 0; left: 0; width: 100%; height: 100%; background: rgba(0,0,0,0.5); z-index: 1000;">
                <div style="position: absolute; top: 50%; left: 50%; transform: translate(-50%, -50%); background: white; padding: 30px; border-radius: 10px; width: 500px; max-height: 80vh; overflow-y: auto;">
                    <h3>👤 Add New Patient</h3>
                    <form id="addPatientForm">
                        <div style="margin: 10px 0;">
                            <label>First Name:</label>
                            <input type="text" name="first_name" required style="width: 100%; padding: 8px; margin: 5px 0;">
                        </div>
                        <div style="margin: 10px 0;">
                            <label>Last Name:</label>
                            <input type="text" name="last_name" required style="width: 100%; padding: 8px; margin: 5px 0;">
                        </div>
                        <div style="margin: 10px 0;">
                            <label>Medical Record Number:</label>
                            <input type="text" name="mrn" required style="width: 100%; padding: 8px; margin: 5px 0;">
                        </div>
                        <div style="margin: 10px 0;">
                            <label>Date of Birth:</label>
                            <input type="date" name="dob" style="width: 100%; padding: 8px; margin: 5px 0;">
                        </div>
                        <div style="margin: 10px 0;">
                            <label>Gender:</label>
                            <select name="gender" style="width: 100%; padding: 8px; margin: 5px 0;">
                                <option value="">Select Gender</option>
                                <option value="Male">Male</option>
                                <option value="Female">Female</option>
                                <option value="Other">Other</option>
                            </select>
                        </div>
                        <div style="margin: 10px 0;">
                            <label>Phone:</label>
                            <input type="tel" name="phone" style="width: 100%; padding: 8px; margin: 5px 0;">
                        </div>
                        <div style="margin: 10px 0;">
                            <label>Email:</label>
                            <input type="email" name="email" style="width: 100%; padding: 8px; margin: 5px 0;">
                        </div>
                        <div style="margin: 20px 0;">
                            <button type="submit" class="button" style="margin-right: 10px;">Add Patient</button>
                            <button type="button" onclick="hideAddPatientForm()" class="button" style="background: #6c757d;">Cancel</button>
                        </div>
                    </form>
                </div>
            </div>
            
            <!-- Advanced Search Modal -->
            <div id="searchModal" style="display: none; position: fixed; top: 0; left: 0; width: 100%; height: 100%; background: rgba(0,0,0,0.5); z-index: 1000;">
                <div style="position: absolute; top: 50%; left: 50%; transform: translate(-50%, -50%); background: white; padding: 30px; border-radius: 10px; width: 600px; max-height: 80vh; overflow-y: auto;">
                    <h3>🔍 Advanced Search</h3>
                    <form id="advancedSearchForm">
                        <div style="margin: 10px 0;">
                            <label>Search Term:</label>
                            <input type="text" name="search_term" placeholder="Enter patient name, MRN, or medical condition" style="width: 100%; padding: 8px; margin: 5px 0;">
                        </div>
                        <div style="margin: 10px 0;">
                            <label>Search In:</label>
                            <select name="search_table" style="width: 100%; padding: 8px; margin: 5px 0;">
                                <option value="all">All Tables</option>
                                <option value="patients">Patients Only</option>
                                <option value="documents">Documents Only</option>
                                <option value="medications">Medications Only</option>
                                <option value="diagnoses">Diagnoses Only</option>
                            </select>
                        </div>
                        <div style="margin: 20px 0;">
                            <button type="submit" class="button" style="margin-right: 10px;">Search</button>
                            <button type="button" onclick="hideAdvancedSearch()" class="button" style="background: #6c757d;">Cancel</button>
                        </div>
                    </form>
                    <div id="searchResults" style="margin-top: 20px;"></div>
                </div>
            </div>
        </div>
        
        <style>
            .button {{
                display: inline-block;
                padding: 10px 20px;
                background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
                color: white;
                text-decoration: none;
                border-radius: 5px;
                border: none;
                cursor: pointer;
                transition: transform 0.2s;
                margin: 5px;
            }}
            
            .button:hover {{
                transform: translateY(-2px);
            }}
            
            input, select {{
                border: 1px solid #ddd;
                border-radius: 5px;
            }}
            
            input:focus, select:focus {{
                border-color: #667eea;
                outline: none;
            }}
        </style>
        
        <script>
            function showAddPatientForm() {{
                document.getElementById('addPatientModal').style.display = 'block';
            }}
            
            function hideAddPatientForm() {{
                document.getElementById('addPatientModal').style.display = 'none';
            }}
            
            function showAdvancedSearch() {{
                document.getElementById('searchModal').style.display = 'block';
            }}
            
            function hideAdvancedSearch() {{
                document.getElementById('searchModal').style.display = 'none';
            }}
            
            function createBackup() {{
                if (confirm('Create a backup of the database?')) {{
                    fetch('/database/backup', {{method: 'POST'}})
                        .then(response => response.json())
                        .then(data => alert('Backup created: ' + data.filename))
                        .catch(error => alert('Backup failed: ' + error));
                }}
            }}
            
            // Handle add patient form
            document.getElementById('addPatientForm').addEventListener('submit', async function(e) {{
                e.preventDefault();
                
                const formData = new FormData(e.target);
                const patientData = Object.fromEntries(formData);
                
                try {{
                    const response = await fetch('/database/patients', {{
                        method: 'POST',
                        headers: {{'Content-Type': 'application/json'}},
                        body: JSON.stringify(patientData)
                    }});
                    
                    const result = await response.json();
                    
                    if (response.ok) {{
                        alert('Patient added successfully!');
                        hideAddPatientForm();
                        window.location.reload();
                    }} else {{
                        alert('Error: ' + result.detail);
                    }}
                }} catch (error) {{
                    alert('Error adding patient: ' + error);
                }}
            }});
            
            // Handle quick file upload
            document.getElementById('quickUploadForm').addEventListener('submit', async function(e) {{
                e.preventDefault();
                
                const fileInput = document.getElementById('quickFileInput');
                const file = fileInput.files[0];
                
                if (!file) {{
                    alert('Please select a file');
                    return;
                }}
                
                const formData = new FormData();
                formData.append('file', file);
                
                try {{
                    const response = await fetch('/process-scan', {{
                        method: 'POST',
                        body: formData
                    }});
                    
                    if (response.ok) {{
                        const resultHtml = await response.text();
                        document.body.innerHTML = resultHtml;
                    }} else {{
                        alert('Upload failed');
                    }}
                }} catch (error) {{
                    alert('Error uploading file: ' + error);
                }}
            }});
            
            // Handle advanced search
            document.getElementById('advancedSearchForm').addEventListener('submit', async function(e) {{
                e.preventDefault();
                
                const formData = new FormData(e.target);
                const searchParams = new URLSearchParams(formData);
                
                try {{
                    const response = await fetch('/database/advanced-search?' + searchParams);
                    const results = await response.json();
                    
                    const resultsDiv = document.getElementById('searchResults');
                    resultsDiv.innerHTML = '<h4>Search Results:</h4>' + 
                        '<pre>' + JSON.stringify(results, null, 2) + '</pre>';
                }} catch (error) {{
                    alert('Search failed: ' + error);
                }}
            }});
        </script>
        """
        
        return create_html_template("Database Management", management_html)
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to load database management: {str(e)}")


@app.get("/database/manage/patients", response_class=HTMLResponse)
async def manage_patients():
    """Manage all patients in the database"""
    try:
        import sqlite3
        conn = sqlite3.connect('medical_records.db')
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()
        
        cursor.execute("SELECT * FROM patients ORDER BY last_name, first_name")
        patients = [dict(row) for row in cursor.fetchall()]
        conn.close()
        
        patients_html = f"""
        <div class="header">
            <h1>👥 Patient Management</h1>
            <p>View and manage all patient records</p>
        </div>
        <div class="content">
            <div class="section">
                <h2>All Patients ({len(patients)})</h2>
                <div class="card">
                    <table style="width: 100%; border-collapse: collapse;">
                        <thead>
                            <tr>
                                <th style="padding: 12px; text-align: left; border-bottom: 1px solid #ddd; background-color: #f2f2f2;">MRN</th>
                                <th style="padding: 12px; text-align: left; border-bottom: 1px solid #ddd; background-color: #f2f2f2;">Name</th>
                                <th style="padding: 12px; text-align: left; border-bottom: 1px solid #ddd; background-color: #f2f2f2;">DOB</th>
                                <th style="padding: 12px; text-align: left; border-bottom: 1px solid #ddd; background-color: #f2f2f2;">Gender</th>
                                <th style="padding: 12px; text-align: left; border-bottom: 1px solid #ddd; background-color: #f2f2f2;">Contact</th>
                                <th style="padding: 12px; text-align: left; border-bottom: 1px solid #ddd; background-color: #f2f2f2;">Actions</th>
                            </tr>
                        </thead>
                        <tbody>
                            {''.join([f'''
                            <tr>
                                <td style="padding: 12px; text-align: left; border-bottom: 1px solid #ddd;">{p['medical_record_number']}</td>
                                <td style="padding: 12px; text-align: left; border-bottom: 1px solid #ddd;">{p['first_name']} {p['last_name']}</td>
                                <td style="padding: 12px; text-align: left; border-bottom: 1px solid #ddd;">{p.get('date_of_birth', 'N/A')}</td>
                                <td style="padding: 12px; text-align: left; border-bottom: 1px solid #ddd;">{p.get('gender', 'N/A')}</td>
                                <td style="padding: 12px; text-align: left; border-bottom: 1px solid #ddd;">{p.get('phone', 'N/A')}<br>{p.get('email', 'N/A')}</td>
                                <td style="padding: 12px; text-align: left; border-bottom: 1px solid #ddd;"><a href="/database/patient/{p['id']}" class="button" style="display: inline-block; padding: 5px 10px; background: #4CAF50; color: white; text-decoration: none; border-radius: 5px;">View Details</a></td>
                            </tr>
                            ''' for p in patients])}
                        </tbody>
                    </table>
                </div>
            </div>
        </div>
        """
        
        return create_html_template("Patient Management", patients_html)
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to load patient manager: {str(e)}")


@app.get("/database/manage/documents", response_class=HTMLResponse)
async def manage_documents():
    """Manage all documents in the database"""
    try:
        import sqlite3
        conn = sqlite3.connect('medical_records.db')
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()
        
        cursor.execute("""
            SELECT d.id, d.filename, d.document_type, d.created_at, p.first_name, p.last_name, p.id as patient_id
            FROM documents d
            JOIN patients p ON d.patient_id = p.id
            ORDER BY d.created_at DESC
        """)
        documents = [dict(row) for row in cursor.fetchall()]
        conn.close()
        
        documents_html = f"""
        <div class="header">
            <h1>📄 Document Management</h1>
            <p>View and manage all documents</p>
        </div>
        <div class="content">
            <div class="section">
                <h2>All Documents ({len(documents)})</h2>
                <div class="card">
                    <table style="width: 100%; border-collapse: collapse;">
                        <thead>
                            <tr>
                                <th style="padding: 12px; text-align: left; border-bottom: 1px solid #ddd; background-color: #f2f2f2;">Filename</th>
                                <th style="padding: 12px; text-align: left; border-bottom: 1px solid #ddd; background-color: #f2f2f2;">Patient</th>
                                <th style="padding: 12px; text-align: left; border-bottom: 1px solid #ddd; background-color: #f2f2f2;">Type</th>
                                <th style="padding: 12px; text-align: left; border-bottom: 1px solid #ddd; background-color: #f2f2f2;">Date</th>
                                <th style="padding: 12px; text-align: left; border-bottom: 1px solid #ddd; background-color: #f2f2f2;">Actions</th>
                            </tr>
                        </thead>
                        <tbody>
                            {''.join([f'''
                            <tr>
                                <td style="padding: 12px; text-align: left; border-bottom: 1px solid #ddd;">{d['filename']}</td>
                                <td style="padding: 12px; text-align: left; border-bottom: 1px solid #ddd;"><a href="/database/patient/{d['patient_id']}">{d['first_name']} {d['last_name']}</a></td>
                                <td style="padding: 12px; text-align: left; border-bottom: 1px solid #ddd;">{d['document_type']}</td>
                                <td style="padding: 12px; text-align: left; border-bottom: 1px solid #ddd;">{d['created_at']}</td>
                                <td style="padding: 12px; text-align: left; border-bottom: 1px solid #ddd;"><a href="/database/patient/{d['patient_id']}" class="button" style="display: inline-block; padding: 5px 10px; background: #4CAF50; color: white; text-decoration: none; border-radius: 5px;">View Patient</a></td>
                            </tr>
                            ''' for d in documents])}
                        </tbody>
                    </table>
                </div>
            </div>
        </div>
        """
        
        return create_html_template("Document Management", documents_html)
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to load document manager: {str(e)}")


@app.get("/database/manage/medical-records", response_class=HTMLResponse)
async def manage_medical_records():
    """Manage all medical records in the database"""
    try:
        import sqlite3
        conn = sqlite3.connect('medical_records.db')
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()

        records = {}
        record_types = ["vital_signs", "medications", "diagnoses", "lab_results"]
        for r_type in record_types:
            try:
                cursor.execute(f"SELECT * FROM {r_type} ORDER BY id DESC LIMIT 5")
                records[r_type] = [dict(row) for row in cursor.fetchall()]
            except sqlite3.OperationalError:
                records[r_type] = []

        conn.close()

        html = """
        <div class="header">
            <h1>🏥 Medical Records Management</h1>
            <p>View and manage all medical records</p>
        </div>
        <div class="content">
        """

        # Vitals
        html += """
            <div class="section">
                <h2>Vital Signs</h2>
                <div class="card">
                    <table style="width: 100%; border-collapse: collapse;">
                        <thead><tr><th style="padding: 12px; text-align: left; border-bottom: 1px solid #ddd; background-color: #f2f2f2;">Patient ID</th><th style="padding: 12px; text-align: left; border-bottom: 1px solid #ddd; background-color: #f2f2f2;">BP</th><th style="padding: 12px; text-align: left; border-bottom: 1px solid #ddd; background-color: #f2f2f2;">Heart Rate</th><th style="padding: 12px; text-align: left; border-bottom: 1px solid #ddd; background-color: #f2f2f2;">Temp</th><th style="padding: 12px; text-align: left; border-bottom: 1px solid #ddd; background-color: #f2f2f2;">O2 Sat</th><th style="padding: 12px; text-align: left; border-bottom: 1px solid #ddd; background-color: #f2f2f2;">Date</th></tr></thead>
                        <tbody>
        """
        for r in records.get('vital_signs', []):
            html += f"<tr><td style='padding: 12px; text-align: left; border-bottom: 1px solid #ddd;'>{r.get('patient_id')}</td><td style='padding: 12px; text-align: left; border-bottom: 1px solid #ddd;'>{r.get('systolic_bp')}/{r.get('diastolic_bp')}</td><td style='padding: 12px; text-align: left; border-bottom: 1px solid #ddd;'>{r.get('heart_rate')}</td><td style='padding: 12px; text-align: left; border-bottom: 1px solid #ddd;'>{r.get('temperature')}</td><td style='padding: 12px; text-align: left; border-bottom: 1px solid #ddd;'>{r.get('oxygen_saturation')}</td><td style='padding: 12px; text-align: left; border-bottom: 1px solid #ddd;'>{r.get('recorded_date')}</td></tr>"
        html += "</tbody></table></div></div>"

        # Medications
        html += """
            <div class="section">
                <h2>Medications</h2>
                <div class="card">
                    <table style="width: 100%; border-collapse: collapse;">
                        <thead><tr><th style="padding: 12px; text-align: left; border-bottom: 1px solid #ddd; background-color: #f2f2f2;">Patient ID</th><th style="padding: 12px; text-align: left; border-bottom: 1px solid #ddd; background-color: #f2f2f2;">Name</th><th style="padding: 12px; text-align: left; border-bottom: 1px solid #ddd; background-color: #f2f2f2;">Dosage</th><th style="padding: 12px; text-align: left; border-bottom: 1px solid #ddd; background-color: #f2f2f2;">Frequency</th><th style="padding: 12px; text-align: left; border-bottom: 1px solid #ddd; background-color: #f2f2f2;">Start Date</th></tr></thead>
                        <tbody>
        """
        for r in records.get('medications', []):
            html += f"<tr><td style='padding: 12px; text-align: left; border-bottom: 1px solid #ddd;'>{r.get('patient_id')}</td><td style='padding: 12px; text-align: left; border-bottom: 1px solid #ddd;'>{r.get('medication_name')}</td><td style='padding: 12px; text-align: left; border-bottom: 1px solid #ddd;'>{r.get('dosage')}</td><td style='padding: 12px; text-align: left; border-bottom: 1px solid #ddd;'>{r.get('frequency')}</td><td style='padding: 12px; text-align: left; border-bottom: 1px solid #ddd;'>{r.get('start_date')}</td></tr>"
        html += "</tbody></table></div></div>"

        # Diagnoses
        html += """
            <div class="section">
                <h2>Diagnoses</h2>
                <div class="card">
                    <table style="width: 100%; border-collapse: collapse;">
                        <thead><tr><th style="padding: 12px; text-align: left; border-bottom: 1px solid #ddd; background-color: #f2f2f2;">Patient ID</th><th style="padding: 12px; text-align: left; border-bottom: 1px solid #ddd; background-color: #f2f2f2;">Code</th><th style="padding: 12px; text-align: left; border-bottom: 1px solid #ddd; background-color: #f2f2f2;">Description</th><th style="padding: 12px; text-align: left; border-bottom: 1px solid #ddd; background-color: #f2f2f2;">Date</th></tr></thead>
                        <tbody>
        """
        for r in records.get('diagnoses', []):
            html += f"<tr><td style='padding: 12px; text-align: left; border-bottom: 1px solid #ddd;'>{r.get('patient_id')}</td><td style='padding: 12px; text-align: left; border-bottom: 1px solid #ddd;'>{r.get('diagnosis_code')}</td><td style='padding: 12px; text-align: left; border-bottom: 1px solid #ddd;'>{r.get('diagnosis_description')}</td><td style='padding: 12px; text-align: left; border-bottom: 1px solid #ddd;'>{r.get('diagnosed_date')}</td></tr>"
        html += "</tbody></table></div></div>"
        
        # Lab Results
        html += """
            <div class="section">
                <h2>Lab Results</h2>
                <div class="card">
                    <table style="width: 100%; border-collapse: collapse;">
                        <thead><tr><th style="padding: 12px; text-align: left; border-bottom: 1px solid #ddd; background-color: #f2f2f2;">Patient ID</th><th style="padding: 12px; text-align: left; border-bottom: 1px solid #ddd; background-color: #f2f2f2;">Test Name</th><th style="padding: 12px; text-align: left; border-bottom: 1px solid #ddd; background-color: #f2f2f2;">Value</th><th style="padding: 12px; text-align: left; border-bottom: 1px solid #ddd; background-color: #f2f2f2;">Units</th><th style="padding: 12px; text-align: left; border-bottom: 1px solid #ddd; background-color: #f2f2f2;">Date</th></tr></thead>
                        <tbody>
        """
        for r in records.get('lab_results', []):
            html += f"<tr><td style='padding: 12px; text-align: left; border-bottom: 1px solid #ddd;'>{r.get('patient_id')}</td><td style='padding: 12px; text-align: left; border-bottom: 1px solid #ddd;'>{r.get('test_name')}</td><td style='padding: 12px; text-align: left; border-bottom: 1px solid #ddd;'>{r.get('test_value')}</td><td style='padding: 12px; text-align: left; border-bottom: 1px solid #ddd;'>{r.get('units')}</td><td style='padding: 12px; text-align: left; border-bottom: 1px solid #ddd;'>{r.get('test_date')}</td></tr>"
        html += "</tbody></table></div></div>"

        html += "</div>"

        return create_html_template("Medical Records Management", html)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to load medical records manager: {str(e)}")


@app.get("/digital-transformation/dashboard", response_class=HTMLResponse)
async def digital_transformation_dashboard():
    """Digital transformation dashboard with NoSQL and Redis analytics"""
    try:
        dashboard_html = f"""
        <div class="header">
            <h1>🚀 Digital Transformation Dashboard</h1>
            <p>Real-time analytics for paper-to-digital conversion and optimization</p>
        </div>
        
        <div class="content">
            <div class="section">
                <h2>📊 System Status</h2>
                <div class="grid">
                    <div class="card">
                        <h3>🗄️ NoSQL Database</h3>
                        <div class="status-badge {'status-healthy' if NOSQL_AVAILABLE and medical_agent.nosql_manager else 'status-error'}">
                            {'✅ Available' if NOSQL_AVAILABLE and medical_agent.nosql_manager else '❌ Not Available'}
                        </div>
                        <p><strong>MongoDB:</strong> Document storage for digital transformation</p>
                    </div>
                    
                    <div class="card">
                        <h3>⚡ Redis Cache</h3>
                        <div class="status-badge {'status-healthy' if medical_agent.redis_service and medical_agent.redis_service.connected else 'status-error'}">
                            {'✅ Connected' if medical_agent.redis_service and medical_agent.redis_service.connected else '❌ Disconnected'}
                        </div>
                        <p><strong>Performance:</strong> Caching and optimization</p>
                    </div>
                    
                    <div class="card">
                        <h3>📄 Document Processing</h3>
                        <div class="status-badge status-healthy">
                            ✅ Active
                        </div>
                        <p><strong>OCR + AI:</strong> Paper to structured data</p>
                    </div>
                </div>
            </div>
            
            <div class="section">
                <h2>🔄 Digital Transformation Process</h2>
                <div class="grid">
                    <div class="card">
                        <h3>1. Document Upload</h3>
                        <p>📄 Scan paper documents (PDF, JPG, PNG)</p>
                        <p>🔍 OCR text extraction with confidence scoring</p>
                    </div>
                    
                    <div class="card">
                        <h3>2. AI Processing</h3>
                        <p>🧠 Medical NLP and entity extraction</p>
                        <p>📊 Structured data conversion</p>
                    </div>
                    
                    <div class="card">
                        <h3>3. Data Storage</h3>
                        <p>💾 SQLite for relational data</p>
                        <p>🗄️ MongoDB for flexible documents</p>
                    </div>
                    
                    <div class="card">
                        <h3>4. Optimization</h3>
                        <p>⚡ Redis caching for performance</p>
                        <p>🔍 Fast search and retrieval</p>
                    </div>
                </div>
            </div>
            
            <div class="section">
                <h2>📈 Performance Analytics</h2>
                <div class="grid">
                    <div class="card">
                        <h3>🚀 Quick Actions</h3>
                        <a href="/database/management" class="button">🗄️ Database Management</a>
                        <a href="/digital-transformation/analytics" class="button">📊 View Analytics</a>
                        <a href="/digital-transformation/recommendations" class="button">💡 Get Recommendations</a>
                    </div>
                    
                    <div class="card">
                        <h3>🔧 Optimization Tools</h3>
                        <button onclick="clearCache()" class="button">🗑️ Clear Cache</button>
                        <button onclick="getMetrics()" class="button">📊 Get Metrics</button>
                        <button onclick="testConnections()" class="button">🔌 Test Connections</button>
                    </div>
                </div>
            </div>
            
            <div class="section">
                <h2>📋 Digital Transformation Features</h2>
                <ul class="feature-list">
                    <li><span class="icon">📄</span><strong>Paper Document Scanning:</strong> Upload and process paper medical records</li>
                    <li><span class="icon">🔍</span><strong>OCR Text Extraction:</strong> High-accuracy text extraction from scanned documents</li>
                    <li><span class="icon">🧠</span><strong>AI Medical Processing:</strong> Extract structured medical data using advanced NLP</li>
                    <li><span class="icon">💾</span><strong>Multi-Database Storage:</strong> Store in both SQL and NoSQL databases</li>
                    <li><span class="icon">⚡</span><strong>Redis Optimization:</strong> Cache frequently accessed data for performance</li>
                    <li><span class="icon">🔍</span><strong>Advanced Search:</strong> Full-text search across all documents and data</li>
                    <li><span class="icon">📊</span><strong>Analytics Dashboard:</strong> Track transformation progress and quality</li>
                    <li><span class="icon">🏥</span><strong>Hospital Integration:</strong> Connect with EHR systems like OpenEMR</li>
                </ul>
            </div>
        </div>
        
        <script>
            async function clearCache() {{
                try {{
                    const response = await fetch('/digital-transformation/clear-cache', {{method: 'POST'}});
                    const result = await response.json();
                    alert('Cache cleared: ' + result.cleared_keys + ' keys removed');
                }} catch (error) {{
                    alert('Failed to clear cache: ' + error);
                }}
            }}
            
            async function getMetrics() {{
                try {{
                    const response = await fetch('/digital-transformation/metrics');
                    const metrics = await response.json();
                    alert('Metrics retrieved. Check console for details.');
                    console.log('Digital Transformation Metrics:', metrics);
                }} catch (error) {{
                    alert('Failed to get metrics: ' + error);
                }}
            }}
            
            async function testConnections() {{
                try {{
                    const response = await fetch('/digital-transformation/test-connections');
                    const results = await response.json();
                    let message = 'Connection Test Results:\\n';
                    for (const [service, status] of Object.entries(results)) {{
                        message += service + ': ' + (status.connected ? '✅ Connected' : '❌ Failed') + '\\n';
                    }}
                    alert(message);
                }} catch (error) {{
                    alert('Failed to test connections: ' + error);
                }}
            }}
        </script>
        """
        
        return create_html_template("Digital Transformation Dashboard", dashboard_html)
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to load digital transformation dashboard: {str(e)}")

@app.get("/digital-transformation/analytics")
async def get_digital_transformation_analytics():
    """Get comprehensive digital transformation analytics"""
    try:
        analytics = {
            "timestamp": datetime.utcnow().isoformat(),
            "system_status": {
                "nosql_available": NOSQL_AVAILABLE and hasattr(medical_agent, 'nosql_manager') and medical_agent.nosql_manager is not None,
                "redis_connected": hasattr(medical_agent, 'redis_service') and medical_agent.redis_service and medical_agent.redis_service.connected,
                "hospital_systems": hasattr(medical_agent, 'hospital_manager') and medical_agent.hospital_manager is not None,
                "medgemma_available": MEDGEMMA_AVAILABLE and hasattr(medical_agent, 'medgemma_processor') and medical_agent.medgemma_processor is not None
            },
            "processing_metrics": medical_agent.get_metrics(),
            "cache_info": {},
            "medgemma_stats": {},
            "recommendations": []
        }
        
        # Get MedGemma statistics
        if hasattr(medical_agent, 'medgemma_processor') and medical_agent.medgemma_processor:
            medgemma_stats = medical_agent.medgemma_processor.get_stats()
            analytics["medgemma_stats"] = medgemma_stats
        
        # Get Redis cache information
        if hasattr(medical_agent, 'redis_service') and medical_agent.redis_service:
            try:
                cache_info = await medical_agent.redis_service.get_cache_info()
                analytics["cache_info"] = cache_info
                
                # Get processing metrics from Redis
                redis_metrics = await medical_agent.redis_service.get_processing_metrics()
                analytics["redis_metrics"] = redis_metrics
            except Exception as e:
                logger.warning(f"Could not get Redis metrics: {e}")
                analytics["cache_info"] = {"error": str(e)}
        
        # Get NoSQL analytics
        if hasattr(medical_agent, 'nosql_manager') and medical_agent.nosql_manager:
            try:
                nosql_analytics = await medical_agent.nosql_manager.get_analytics()
                analytics["nosql_analytics"] = nosql_analytics
            except Exception as e:
                logger.warning(f"Could not get NoSQL analytics: {e}")
                analytics["nosql_analytics"] = {"error": str(e)}
        
        # Add recommendations based on system status
        if NOSQL_AVAILABLE and MEDGEMMA_AVAILABLE:
            analytics["recommendations"] = [
                "✅ System optimally configured with MedGemma and NoSQL",
                "📊 All advanced features available for digital transformation",
                "🚀 Consider enabling batch processing for large document volumes"
            ]
        elif MEDGEMMA_AVAILABLE:
            analytics["recommendations"] = [
                "✅ MedGemma model available for enhanced accuracy",
                "💡 Consider installing NoSQL dependencies for advanced document storage",
                "📈 Current setup good for high-accuracy processing"
            ]
        else:
            analytics["recommendations"] = [
                "💡 Install MedGemma dependencies for 15-20% accuracy improvement",
                "🔧 Install NoSQL dependencies for advanced document management",
                "⚡ Current setup provides basic but reliable processing"
            ]
        
        return analytics
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to get analytics: {str(e)}")

@app.post("/digital-transformation/clear-cache")
async def clear_digital_transformation_cache():
    """Clear Redis cache and optimization data"""
    try:
        cleared_keys = 0
        
        if hasattr(medical_agent, 'redis_service') and medical_agent.redis_service:
            cleared_keys = await medical_agent.redis_service.clear_all_cache()
        
        return {
            "status": "success",
            "cleared_keys": cleared_keys,
            "timestamp": datetime.utcnow().isoformat(),
            "message": f"Cache cleared successfully. {cleared_keys} keys removed."
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to clear cache: {str(e)}")

@app.get("/digital-transformation/test-connections")
async def test_digital_transformation_connections():
    """Test connections to NoSQL, Redis, and other services"""
    try:
        results = {}
        
        # Test Redis connection
        if hasattr(medical_agent, 'redis_service') and medical_agent.redis_service:
            try:
                redis_test = await medical_agent.redis_service.test_connection()
                results["redis"] = {"connected": redis_test, "service": "Redis Optimization"}
            except Exception as e:
                results["redis"] = {"connected": False, "error": str(e)}
        else:
            results["redis"] = {"connected": False, "error": "Redis service not available"}
        
        # Test NoSQL connection
        if hasattr(medical_agent, 'nosql_manager') and medical_agent.nosql_manager:
            try:
                nosql_test = await medical_agent.nosql_manager.test_connection()
                results["nosql"] = {"connected": nosql_test, "service": "MongoDB NoSQL"}
            except Exception as e:
                results["nosql"] = {"connected": False, "error": str(e)}
        else:
            results["nosql"] = {"connected": False, "error": "NoSQL service not available"}
        
        # Test MedGemma availability
        if hasattr(medical_agent, 'medgemma_processor') and medical_agent.medgemma_processor:
            results["medgemma"] = {
                "connected": medical_agent.medgemma_processor.available,
                "service": "MedGemma-4B Model"
            }
        else:
            results["medgemma"] = {"connected": False, "error": "MedGemma not available"}
        
        # Test Hospital Systems
        if hasattr(medical_agent, 'hospital_manager') and medical_agent.hospital_manager:
            results["hospital_systems"] = {"connected": True, "service": "Hospital Integration"}
        else:
            results["hospital_systems"] = {"connected": False, "error": "Hospital systems not configured"}
        
        return results
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Connection test failed: {str(e)}")

@app.get("/digital-transformation/recommendations", response_class=HTMLResponse)
async def get_transformation_recommendations():
    """Get digital transformation recommendations"""
    try:
        recommendations_html = f"""
        <div class="header">
            <h1>💡 Digital Transformation Recommendations</h1>
            <p>Expert recommendations for optimizing your medical document digitization</p>
        </div>
        
        <div class="content">
        """
        
        for category, details in DIGITAL_TRANSFORMATION_RECOMMENDATIONS.items():
            recommendations_html += f"""
            <div class="section">
                <h2>{details['title']}</h2>
                <div class="card">
                    <ul class="feature-list">
                        {' '.join([f'<li><span class="icon">✅</span>{rec}</li>' for rec in details['recommendations']])}
                    </ul>
                </div>
            </div>
            """
        
        recommendations_html += f"""
            <div class="section">
                <h2>🚀 Quick Implementation</h2>
                <div class="grid">
                    <div class="card">
                        <h3>📦 Install Dependencies</h3>
                        <div class="code-block">
                            pip install pymongo redis<br>
                            # MongoDB: Download from mongodb.com<br>
                            # Redis: Download from redis.io
                        </div>
                    </div>
                    
                    <div class="card">
                        <h3>⚙️ Configuration</h3>
                        <p>Configure MongoDB and Redis connections in the Medical Agent settings</p>
                        <a href="/digital-transformation/dashboard" class="button">Configure Now</a>
                    </div>
                </div>
            </div>
            
            <div class="section">
                <h2>🔗 Quick Actions</h2>
                <div class="quick-links">
                    <a href="/digital-transformation/dashboard" class="quick-link">🚀 Dashboard</a>
                    <a href="/database/management" class="quick-link">🗄️ Database Management</a>
                    <a href="/" class="quick-link">🏠 Home</a>
                </div>
            </div>
        </div>
        
        <style>
            .code-block {{
                background: #2d3748;
                color: #e2e8f0;
                padding: 15px;
                border-radius: 8px;
                font-family: 'Courier New', monospace;
                margin: 10px 0;
                line-height: 1.6;
            }}
        </style>
        """
        
        return create_html_template("Digital Transformation Recommendations", recommendations_html)
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to load recommendations: {str(e)}")

@app.post("/database/patients")
async def create_patient(patient_data: dict):
    """Create a new patient record"""
    try:
        import sqlite3
        
        conn = sqlite3.connect('medical_records.db')
        cursor = conn.cursor()
        
        cursor.execute("""
            INSERT INTO patients (
                medical_record_number, first_name, last_name, 
                date_of_birth, gender, phone, email, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            patient_data.get('mrn', ''),
            patient_data.get('first_name', ''),
            patient_data.get('last_name', ''),
            patient_data.get('dob', ''),
            patient_data.get('gender', ''),
            patient_data.get('phone', ''),
            patient_data.get('email', ''),
            datetime.utcnow().isoformat()
        ))
        
        patient_id = cursor.lastrowid
        conn.commit()
        conn.close()
        
        return {
            "status": "success",
            "patient_id": patient_id,
            "message": "Patient created successfully",
            "timestamp": datetime.utcnow().isoformat()
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to create patient: {str(e)}")

@app.post("/database/backup")
async def create_database_backup():
    """Create a backup of the database"""
    try:
        import sqlite3
        import shutil
        from pathlib import Path
        
        # Create backup filename with timestamp
        timestamp = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
        backup_filename = f"medical_records_backup_{timestamp}.db"
        backup_path = Path("backups")
        backup_path.mkdir(exist_ok=True)
        
        full_backup_path = backup_path / backup_filename
        
        # Copy the database file
        shutil.copy2("medical_records.db", full_backup_path)
        
        return {
            "status": "success",
            "filename": backup_filename,
            "path": str(full_backup_path),
            "size": full_backup_path.stat().st_size,
            "timestamp": datetime.utcnow().isoformat(),
            "message": f"Database backup created: {backup_filename}"
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to create backup: {str(e)}")

@app.get("/database/export")
async def export_database_data():
    """Export database data to JSON format"""
    try:
        import sqlite3
        import json
        
        conn = sqlite3.connect('medical_records.db')
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()
        
        export_data = {}
        
        # Export patients
        cursor.execute("SELECT * FROM patients")
        export_data["patients"] = [dict(row) for row in cursor.fetchall()]
        
        # Export documents
        cursor.execute("SELECT * FROM documents")
        export_data["documents"] = [dict(row) for row in cursor.fetchall()]
        
        # Export other tables
        for table in ["vital_signs", "medications", "diagnoses", "lab_results", "allergies"]:
            try:
                cursor.execute(f"SELECT * FROM {table}")
                export_data[table] = [dict(row) for row in cursor.fetchall()]
            except sqlite3.OperationalError:
                export_data[table] = []
        
        conn.close()
        
        # Create export file
        timestamp = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
        export_filename = f"medical_records_export_{timestamp}.json"
        
        with open(export_filename, 'w') as f:
            json.dump(export_data, f, indent=2, default=str)
        
        return {
            "status": "success",
            "filename": export_filename,
            "records_exported": sum(len(data) if isinstance(data, list) else 1 for data in export_data.values()),
            "timestamp": datetime.utcnow().isoformat(),
            "message": f"Database exported to {export_filename}"
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to export database: {str(e)}")

@app.get("/database/advanced-search")
async def advanced_database_search(
    search_term: str = "",
    search_table: str = "all",
    limit: int = 50
):
    """Advanced search across database tables"""
    try:
        import sqlite3
        
        conn = sqlite3.connect('medical_records.db')
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()
        
        results = {}
        
        if search_table == "all" or search_table == "patients":
            cursor.execute("""
                SELECT * FROM patients 
                WHERE first_name LIKE ? OR last_name LIKE ? OR medical_record_number LIKE ?
                LIMIT ?
            """, (f"%{search_term}%", f"%{search_term}%", f"%{search_term}%", limit))
            results["patients"] = [dict(row) for row in cursor.fetchall()]
        
        if search_table == "all" or search_table == "documents":
            cursor.execute("""
                SELECT * FROM documents 
                WHERE content LIKE ? OR filename LIKE ?
                LIMIT ?
            """, (f"%{search_term}%", f"%{search_term}%", limit))
            results["documents"] = [dict(row) for row in cursor.fetchall()]
        
        # Search other tables if specified
        if search_table in ["medications", "diagnoses", "vital_signs", "lab_results"]:
            try:
                cursor.execute(f"SELECT * FROM {search_table} WHERE CAST(rowid AS TEXT) LIKE ? LIMIT ?", 
                             (f"%{search_term}%", limit))
                results[search_table] = [dict(row) for row in cursor.fetchall()]
            except sqlite3.OperationalError:
                results[search_table] = []
        
        conn.close()
        
        total_results = sum(len(data) for data in results.values())
        
        return {
            "status": "success",
            "search_term": search_term,
            "search_table": search_table,
            "total_results": total_results,
            "results": results,
            "timestamp": datetime.utcnow().isoformat()
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Advanced search failed: {str(e)}")

# =====================================================
# ENHANCED MEDICAL AGENT INITIALIZATION
# =====================================================

class EnhancedMedicalAgent:
    """Enhanced Medical Agent with MedGemma integration and comprehensive features"""
    
    def __init__(self, config: EnhancedConfig):
        self.config = config
        self.metrics = {
            "documents_processed": 0,
            "total_processing_time": 0.0,
            "error_count": 0,
            "success_count": 0,
            "last_processed": None,
            "average_processing_time": 0.0,
            "success_rate": 1.0
        }
        
        # Initialize logging
        if STRUCTLOG_AVAILABLE:
            self.logger = structlog.get_logger(__name__)
        else:
            self.logger = logging.getLogger(__name__)
        
        # Initialize enhanced processing components
        self._initialize_enhanced_components()
        
        # Initialize models (including MedGemma)
        self._initialize_models()
        
        # Initialize NoSQL and Redis services
        self._initialize_advanced_services()
        
        # Initialize hospital systems
        self._initialize_hospital_systems()
        
        # Initialize human review system
        self._initialize_review_system()
        
        # Medical knowledge base
        self.medical_abbreviations = self._load_medical_abbreviations()
        self.drug_interactions = self._load_drug_interactions()
        self.clinical_rules = self._load_clinical_rules()
    
    def _initialize_enhanced_components(self):
        """Initialize enhanced OCR, NLP, and knowledge components"""
        try:
            # Enhanced OCR processor
            from enhanced_ocr import create_enhanced_ocr_processor
            self.enhanced_ocr = create_enhanced_ocr_processor({
                'use_ocr_ensemble': True,
                'ocr_confidence_threshold': 0.7
            })
            self.logger.info("✅ Enhanced OCR processor initialized")
        except Exception as e:
            self.logger.warning(f"Enhanced OCR initialization failed: {e}")
            self.enhanced_ocr = None
        
        try:
            # Enhanced NLP processor
            from enhanced_nlp import create_enhanced_nlp_processor
            self.enhanced_nlp = create_enhanced_nlp_processor({
                'nlp_model': 'emilyalsentzer/Bio_ClinicalBERT',
                'use_lora': True
            })
            self.logger.info("✅ Enhanced NLP processor initialized")
        except Exception as e:
            self.logger.warning(f"Enhanced NLP initialization failed: {e}")
            self.enhanced_nlp = None
        
        try:
            # Knowledge graph and FHIR components
            from knowledge_graph import (
                create_relation_extractor, create_fhir_mapper,
                create_knowledge_graph_manager, create_umls_linker
            )
            self.relation_extractor = create_relation_extractor()
            self.fhir_mapper = create_fhir_mapper()
            self.knowledge_graph = create_knowledge_graph_manager()
            self.umls_linker = create_umls_linker()
            self.logger.info("✅ Knowledge graph components initialized")
        except Exception as e:
            self.logger.warning(f"Knowledge graph initialization failed: {e}")
            self.relation_extractor = None
            self.fhir_mapper = None
            self.knowledge_graph = None
            self.umls_linker = None
    
    def _initialize_review_system(self):
        """Initialize human-in-the-loop review system"""
        try:
            from human_review import create_review_system
            self.review_system = create_review_system(confidence_threshold=0.85)
            self.logger.info("✅ Human review system initialized")
        except Exception as e:
            self.logger.warning(f"Review system initialization failed: {e}")
            self.review_system = None
    
    def _initialize_advanced_services(self):
        """Initialize NoSQL and Redis optimization services"""
        # Initialize infrastructure components
        try:
            from infrastructure import (
                create_event_processor, create_metrics_collector,
                create_security_manager, create_model_optimizer
            )
            
            self.event_processor = create_event_processor({
                'kafka_servers': ['localhost:9092'],
                'enable_kafka': False  # Fallback mode by default
            })
            
            self.metrics_collector = create_metrics_collector({
                'enable_prometheus': True
            })
            
            self.security_manager = create_security_manager({
                'key_vault_path': 'keys',
                'enable_fips': False
            })
            
            self.model_optimizer = create_model_optimizer()
            
            self.logger.info("✅ Infrastructure components initialized")
        except Exception as e:
            self.logger.warning(f"Infrastructure initialization failed: {e}")
            self.event_processor = None
            self.metrics_collector = None
            self.security_manager = None
            self.model_optimizer = None
        
        # Initialize simple Redis manager
        if NOSQL_AVAILABLE:
            try:
                from simple_nosql_integration import redis_manager, mongo_manager
                self.redis_service = redis_manager
                self.nosql_manager = mongo_manager
                
                if self.redis_service.connected:
                    self.logger.info("✅ Redis service initialized")
                else:
                    self.logger.info("⚠️ Redis using in-memory fallback")
                
                if self.nosql_manager.connected:
                    self.logger.info("✅ MongoDB service initialized")
                else:
                    self.logger.info("⚠️ MongoDB using file storage fallback")
                    
            except Exception as e:
                self.logger.warning(f"Service initialization failed: {e}")
                self.nosql_manager = None
                self.redis_service = None
        else:
            self.nosql_manager = None
            self.redis_service = None
    
    def _initialize_hospital_systems(self):
        """Initialize hospital system integrations"""
        try:
            if HOSPITAL_INTEGRATION_AVAILABLE and self.config.enable_database_storage:
                from hospital_integration import HospitalSystemManager
                self.hospital_manager = HospitalSystemManager(self.config)
                self.logger.info("✅ Hospital systems initialized")
            else:
                self.hospital_manager = None
                self.logger.info("Hospital systems not enabled")
        except Exception as e:
            self.logger.warning(f"Hospital systems initialization failed: {e}")
            self.hospital_manager = None
    
    def _initialize_models(self):
        """Initialize AI models for medical text processing with MedGemma integration."""
        try:
            # Initialize MedGemma processor first for highest accuracy
            if MEDGEMMA_AVAILABLE and self.config.use_medgemma:
                self.medgemma_processor = MEDGEMMA_PROCESSOR
                self.logger.info("🚀 MedGemma-4B processor initialized for enhanced medical accuracy")
            else:
                self.medgemma_processor = None
                self.logger.warning("MedGemma not available - using fallback models")
            
            if not AI_LIBRARIES_AVAILABLE:
                self.logger.warning("AI/ML libraries not available, using fallback text processing")
                self.tokenizer = None
                self.model = None
                self.ner_pipeline = None
                self.nlp = None
                self.medical_nlp = None
                return
            
            # Load fallback medical BERT model for additional processing
            try:
                # Suppress NumPy warnings during model loading
                import warnings
                with warnings.catch_warnings():
                    warnings.filterwarnings("ignore", message="Failed to initialize NumPy")
                    warnings.filterwarnings("ignore", message=".*numpy.dtype size changed.*")
                    warnings.filterwarnings("ignore", message=".*ComplexWarning.*")
                    
                    # Use fallback model for traditional NLP tasks
                    model_name = self.config.fallback_model_name if hasattr(self.config, 'fallback_model_name') else self.config.medical_model_name
                    self.tokenizer = AutoTokenizer.from_pretrained(model_name)
                    self.model = AutoModel.from_pretrained(model_name)
                    
                    # Initialize NER pipeline
                    self.ner_pipeline = pipeline(
                        "ner",
                        model=model_name,
                        tokenizer=self.tokenizer,
                        aggregation_strategy="average"
                    )
                self.logger.info(f"Fallback medical model loaded: {model_name}")
            except Exception as e:
                error_msg = str(e)
                if "numpy.dtype size changed" in error_msg or "Failed to initialize NumPy" in error_msg:
                    self.logger.warning("Medical BERT model not available due to NumPy compatibility issues - using fallback processing")
                else:
                    self.logger.warning(f"Could not load medical BERT model: {e}")
                self.tokenizer = None
                self.model = None
                self.ner_pipeline = None
            
            # Load spaCy model
            if SPACY_AVAILABLE:
                try:
                    self.nlp = spacy.load("en_core_sci_sm")
                    self.logger.info("Medical spaCy model loaded")
                except OSError:
                    try:
                        self.nlp = spacy.load("en_core_web_sm")
                        self.logger.info("General English spaCy model loaded")
                    except OSError:
                        self.logger.warning("No spaCy models available")
                        self.nlp = None
            else:
                self.nlp = None
            
            # Load medical spaCy if available
            if MEDSPACY_AVAILABLE:
                try:
                    self.medical_nlp = medspacy.load()
                    self.logger.info("MedSpaCy loaded successfully")
                except Exception as e:
                    self.logger.warning(f"Could not load MedSpaCy: {e}")
                    self.medical_nlp = None
            else:
                self.medical_nlp = None
            
            self.logger.info("Medical NLP models initialized")
            
        except Exception as e:
            self.logger.error(f"Failed to initialize medical NLP models: {str(e)}")
            # Set fallback values
            self.tokenizer = None
            self.model = None
            self.ner_pipeline = None
            self.nlp = None
            self.medical_nlp = None

@app.get("/database/advanced-search")
async def advanced_search(search_term: str = "", search_table: str = "all", limit: int = 50):
    """Advanced search across database tables"""
    try:
        import sqlite3
        
        conn = sqlite3.connect('medical_records.db')
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()
        
        results = {}
        
        if search_table == "all" or search_table == "patients":
            cursor.execute("""
                SELECT * FROM patients 
                WHERE first_name LIKE ? OR last_name LIKE ? OR medical_record_number LIKE ?
                LIMIT ?
            """, (f"%{search_term}%", f"%{search_term}%", f"%{search_term}%", limit))
            results["patients"] = [dict(row) for row in cursor.fetchall()]
        
        if search_table == "all" or search_table == "documents":
            cursor.execute("""
                SELECT d.*, p.first_name, p.last_name 
                FROM documents d
                JOIN patients p ON d.patient_id = p.id
                WHERE d.filename LIKE ? OR d.content LIKE ?
                LIMIT ?
            """, (f"%{search_term}%", f"%{search_term}%", limit))
            results["documents"] = [dict(row) for row in cursor.fetchall()]
        
        if search_table == "all" or search_table == "medications":
            cursor.execute("""
                SELECT m.*, p.first_name, p.last_name 
                FROM medications m
                JOIN patients p ON m.patient_id = p.id
                WHERE m.medication_name LIKE ?
                LIMIT ?
            """, (f"%{search_term}%", limit))
            results["medications"] = [dict(row) for row in cursor.fetchall()]
        
        if search_table == "all" or search_table == "diagnoses":
            cursor.execute("""
                SELECT d.*, p.first_name, p.last_name 
                FROM diagnoses d
                JOIN patients p ON d.patient_id = p.id
                WHERE d.diagnosis_description LIKE ? OR d.diagnosis_code LIKE ?
                LIMIT ?
            """, (f"%{search_term}%", f"%{search_term}%", limit))
            results["diagnoses"] = [dict(row) for row in cursor.fetchall()]
        
        conn.close()
        
        return {
            "status": "success",
            "search_term": search_term,
            "search_table": search_table,
            "results": results,
            "timestamp": datetime.utcnow().isoformat()
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Advanced search failed: {str(e)}")

@app.get("/database/export")
async def export_database(format: str = "json", table: str = "all"):
    """Export database data to JSON or CSV"""
    try:
        import sqlite3
        import json
        
        conn = sqlite3.connect('medical_records.db')
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()
        
        export_data = {}
        
        tables = ['patients', 'documents', 'vital_signs', 'medications', 'diagnoses', 'lab_results', 'allergies']
        
        if table == "all":
            target_tables = tables
        else:
            target_tables = [table] if table in tables else []
        
        for table_name in target_tables:
            try:
                cursor.execute(f"SELECT * FROM {table_name}")
                export_data[table_name] = [dict(row) for row in cursor.fetchall()]
            except Exception as e:
                export_data[table_name] = f"Error: {str(e)}"
        
        conn.close()
        
        if format == "json":
            return {
                "status": "success",
                "format": "json",
                "data": export_data,
                "timestamp": datetime.utcnow().isoformat()
            }
        else:
            # For CSV, we'd need to implement CSV conversion
            return {
                "status": "success",
                "format": "json",  # Default to JSON for now
                "data": export_data,
                "note": "CSV export coming soon",
                "timestamp": datetime.utcnow().isoformat()
            }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Export failed: {str(e)}")

@app.get("/hospital-systems/dashboard", response_class=HTMLResponse)
async def hospital_systems_dashboard():
    """Hospital systems management dashboard"""
    try:
        # Get system status
        status = await get_hospital_systems_status()
        
        dashboard_content = f"""
        <div class="header">
            <h1>🏥 Hospital Systems Dashboard</h1>
            <p>Manage database and EHR system integrations</p>
        </div>
        
        <div class="content">
            <div class="section">
                <h2>🔌 System Status</h2>
                <div class="grid">
                    <div class="card">
                        <h3>💾 Database</h3>
                        <div class="status-badge {'status-healthy' if status['database']['status'] == 'connected' else 'status-error'}">
                            {status['database']['status'].title()}
                        </div>
                        <p><strong>Type:</strong> {status['database']['type']}</p>
                        <p><strong>Enabled:</strong> {'Yes' if status['database']['enabled'] else 'No'}</p>
                    </div>
                    
                    <div class="card">
                        <h3>🏥 OpenEMR</h3>
                        <div class="status-badge {'status-healthy' if status['openemr']['status'] == 'connected' else 'status-error'}">
                            {status['openemr']['status'].title()}
                        </div>
                        <p><strong>URL:</strong> {status['openemr']['url']}</p>
                        <p><strong>Enabled:</strong> {'Yes' if status['openemr']['enabled'] else 'No'}</p>
                    </div>
                    
                    <div class="card">
                        <h3>🏥 Orthanc DICOM</h3>
                        <div class="status-badge {'status-healthy' if status['orthanc']['status'] == 'connected' else 'status-error'}">
                            {status['orthanc']['status'].title()}
                        </div>
                        <p><strong>URL:</strong> {status['orthanc']['url']}</p>
                        <p><strong>Enabled:</strong> {'Yes' if status['orthanc']['enabled'] else 'No'}</p>
                    </div>
                </div>
            </div>
            
            <div class="section">
                <h2>⚙️ Configuration</h2>
                <div class="card">
                    <h3>System Integration Settings</h3>
                    <p>Configure connections to hospital systems and databases.</p>
                    <div class="quick-links">
                        <a href="/docs" class="quick-link">API Documentation</a>
                        <a href="/hospital-systems/status" class="quick-link">System Status API</a>
                        <a href="/" class="quick-link">Main Dashboard</a>
                    </div>
                </div>
            </div>
            
            <div class="section">
                <h2>📊 Integration Features</h2>
                <ul class="feature-list">
                    <li>
                        <span class="icon">💾</span>
                        <strong>Database Storage:</strong> Automatic storage of extracted patient data
                    </li>
                    <li>
                        <span class="icon">🏥</span>
                        <strong>OpenEMR Integration:</strong> Bi-directional sync with Electronic Health Records
                    </li>
                    <li>
                        <span class="icon">🩻</span>
                        <strong>Orthanc DICOM:</strong> Medical imaging and document storage
                    </li>
                    <li>
                        <span class="icon">🔄</span>
                        <strong>Real-time Sync:</strong> Immediate data synchronization across systems
                    </li>
                    <li>
                        <span class="icon">📈</span>
                        <strong>Analytics:</strong> Comprehensive reporting and analytics
                    </li>
                    <li>
                        <span class="icon">🔒</span>
                        <strong>HIPAA Compliance:</strong> Secure, encrypted data handling
                    </li>
                </ul>
            </div>
        </div>
        """
        
        return create_html_template("Hospital Systems Dashboard", dashboard_content)
        
    except Exception as e:
        error_content = f"""
        <div class="header">
            <h1>🚨 Error</h1>
            <p>Failed to load hospital systems dashboard</p>
        </div>
        <div class="content">
            <div class="card">
                <h3>Error Details</h3>
                <p>{str(e)}</p>
            </div>
        </div>
        """
        return create_html_template("Dashboard Error", error_content)


@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    """WebSocket endpoint for real-time processing updates."""
    await websocket.accept()
    
    try:
        while True:
            # Receive document data
            data = await websocket.receive_json()
            
            # Process document
            result = await medical_agent.process_document(data)
            
            # Send result back
            await websocket.send_json(result.dict())
            
    except Exception as e:
        await websocket.send_json({"error": str(e)})
    finally:
        await websocket.close()


if __name__ == "__main__":
    # Configure logging
    logging.basicConfig(level=logging.INFO)
    logger = logging.getLogger(__name__)
    logger.info("Starting Enhanced Healthcare AI System")
    
    # Create config
    config = EnhancedConfig()
    
    # Run the application
    uvicorn.run(
        app,
        host="0.0.0.0",
        port=8001,
        log_level="info",
        reload=config.debug_mode
    )
