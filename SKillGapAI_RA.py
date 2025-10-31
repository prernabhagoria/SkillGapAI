import streamlit as st
import io
import re
import fitz  # PyMuPDF, for PDF parsing
from docx import Document  # python-docx, for DOCX parsing
from typing import Dict, Any, List, Set
from collections import defaultdict
import html  
from wordcloud import WordCloud  
import matplotlib.pyplot as plt  
import plotly.graph_objects as go  
import plotly.express as px  
import spacy
import os
import random
from spacy.training.example import Example
from spacy.util import minibatch, compounding
import numpy as np
import pandas as pd
import datetime
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image, Table, TableStyle, PageBreak
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib import colors
import tempfile

# --- Imports from skills.py ---
try:
    from skills import SKILL_CATEGORIES, ABBREVIATIONS
except ImportError:
    st.error("Error: 'skills.py' file not found. Please create it with SKILL_CATEGORIES and ABBREVIATIONS.")
    SKILL_CATEGORIES = {'technical_skills': [], 'tools_frameworks': [], 'certifications': [], 'soft_skills': []}
    ABBREVIATIONS = {}

# --- Imports for Semantic Analysis ---
try:
    from sentence_transformers import SentenceTransformer
    from sklearn.metrics.pairwise import cosine_similarity
    from fuzzywuzzy import fuzz
except ImportError:
    st.error("Missing M3 libraries. Please run: pip install sentence-transformers scikit-learn fuzzywuzzy python-Levenshtein")
    st.stop()

# --- Page Configuration ---
st.set_page_config(
    page_title="SkillGapAI - Resume Analyzer",
    page_icon="💼",
    layout="wide"
)

# --- Cache the spaCy NLP Model ---
# This decorator tells Streamlit to run this function only once and cache its result.
# Subsequent calls will return the cached object, significantly speeding up app performance
# especially for heavy objects like NLP models.
@st.cache_resource
def load_spacy_model(model_name="en_core_web_md"):
    """
    Loads the specified spaCy NLP model. If the model is not found, it attempts to download it.
    The loaded model is cached by Streamlit.

    Args:
        model_name (str): The name of the spaCy model to load (e.g., "en_core_web_md").

    Returns:
        spacy.language.Language: The loaded spaCy Language object.
    """
    try:
        # Attempt to load the medium-sized English model
        nlp_model = spacy.load(model_name)
    except OSError:
        # If model is not found, inform user and try to download.
        st.warning(f"spaCy model '{model_name}' not found. Attempting to download now...")
        try:
            from spacy.cli import download
            download(model_name) # Execute spaCy's download command
            nlp_model = spacy.load(model_name) # Try loading again
            st.success(f"Successfully downloaded and loaded '{model_name}'.")
        except Exception as e:
            # If download or subsequent load fails, stop the app.
            st.error(f"Failed to download or load spaCy model '{model_name}'. Error: {e}")
            st.stop()
    return nlp_model

# --- CREATES 'nlp' ---
nlp = load_spacy_model()

# --- File Parser Class ---

class FileParser:
    """
    Handles parsing different file types (.txt, .pdf, .docx)
    and returns structured data about the file content.
    """

    @st.cache_data(show_spinner=False)
    def parse_file(_self, uploaded_file) -> Dict[str, Any]:
        """
        Public method to parse an uploaded file based on its type.
        
        Args:
            _self: The instance of the class (ignored by st.cache_data).
            uploaded_file: An UploadedFile object from st.file_uploader.
        
        Returns:
            A dictionary with parsing results.
        """
        try:
            file_type = uploaded_file.type
            
            if file_type == "text/plain":
                return _self._parse_txt(uploaded_file)
            elif file_type == "application/pdf":
                return _self._parse_pdf(uploaded_file)
            elif file_type == "application/vnd.openxmlformats-officedocument.wordprocessingml.document":
                return _self._parse_docx(uploaded_file)
            else:
                return {
                    "filename": uploaded_file.name,
                    "type": "unsupported",
                    "raw_text": "", "page_count": 0, "word_count": 0,
                    "status": "error",
                    "error_message": f"Unsupported file type: {file_type}"
                }
        except Exception as e:
            return {
                "filename": uploaded_file.name,
                "type": "error",
                "raw_text": "", "page_count": 0, "word_count": 0,
                "status": "error",
                "error_message": f"A critical error occurred: {str(e)}"
            }

    def _parse_txt(self, file) -> Dict[str, Any]:
        """Parses .txt files."""
        text = file.getvalue().decode("utf-8", errors="ignore")
        return {
            "filename": file.name, "type": "TXT",
            "raw_text": text,
            "page_count": 1,
            "word_count": len(text.split()),
            "status": "success", "error_message": None
        }

    def _parse_pdf(self, file) -> Dict[str, Any]:
        """Parses .pdf files using PyMuPDF (fitz)."""
        text = ""
        page_count = 0
        try:
            with fitz.open(stream=file.getvalue(), filetype="pdf") as doc:
                page_count = doc.page_count
                for page in doc:
                    text += page.get_text() + "\n"
            
            if not text.strip():
                return {
                    "filename": file.name, "type": "PDF (Scanned?)",
                    "raw_text": "", "page_count": page_count, "word_count": 0,
                    "status": "error",
                    "error_message": "Failed to extract text. File might be a scanned image. (OCR not yet implemented)."
                }

            return {
                "filename": file.name, "type": "PDF",
                "raw_text": text,
                "page_count": page_count,
                "word_count": len(text.split()),
                "status": "success", "error_message": None
            }
        except Exception as e:
            if "password" in str(e).lower():
                msg = "File is password-protected and cannot be parsed."
            else:
                msg = f"Failed to parse PDF: {str(e)}"
            return {
                "filename": file.name, "type": "PDF",
                "raw_text": "", "page_count": 0, "word_count": 0,
                "status": "error", "error_message": msg
            }

    def _parse_docx(self, file) -> Dict[str, Any]:
        """Parses .docx files using python-docx."""
        text = ""
        try:
            doc = Document(io.BytesIO(file.getvalue()))
            for para in doc.paragraphs:
                text += para.text + "\n"
            
            return {
                "filename": file.name, "type": "DOCX",
                "raw_text": text,
                "page_count": "N/A",
                "word_count": len(text.split()),
                "status": "success", "error_message": None
            }
        except Exception as e:
            return {
                "filename": file.name, "type": "DOCX",
                "raw_text": "", "page_count": 0, "word_count": 0,
                "status": "error", "error_message": f"Failed to parse DOCX: {str(e)}"
            }

# --- Text Preprocessor Class ---

class TextPreprocessor:
    """
    Handles all text cleaning and normalization tasks.
    Removes PII, URLs, and special characters, and normalizes whitespace.
    """

    def __init__(self):
        """
        Pre-compiles regex patterns for efficiency.
        """
        # Regex to find email addresses
        self.email_pattern = re.compile(r'\S+@\S+')
        
        # Regex to find common phone number formats
        self.phone_pattern = re.compile(r'(\+?\d[\s.-]?){7,15}\d')
        
        # Regex to find URLs
        self.url_pattern = re.compile(r'https?://\S+|www\.\S+|\S+\.(com|org|net|gov|edu|io|co)')
        
        # Regex to find any character that is NOT a letter, number, or one of the
        # allowed special characters (+, #, -, .).
        # The hyphen (-) MUST be at the end of the character set.
        self.special_char_pattern = re.compile(r'[^a-zA-Z0-9+#.\s-]')
        
        # Regex to find any sequence of one or more whitespace characters (spaces, tabs, newlines)
        self.whitespace_pattern = re.compile(r'\s+')

    def clean_text(self, text: str) -> str:
        """
        Applies the full cleaning pipeline to a raw text string.
        
        Args:
            text (str): The raw text extracted from a document.
        
        Returns:
            str: The cleaned and normalized text, ready for NLP.
        """
        if not isinstance(text, str):
            return "" # Return empty string if input is not text (e.g., None)

        try:
            # 1. Remove emails
            cleaned_text = self.email_pattern.sub(' ', text)
            
            # 2. Remove phone numbers
            cleaned_text = self.phone_pattern.sub(' ', cleaned_text)
            
            # 3. Remove URLs
            cleaned_text = self.url_pattern.sub(' ', cleaned_text)
            
            # 4. Remove unwanted special characters
            cleaned_text = self.special_char_pattern.sub(' ', cleaned_text)
            
            # 5. Convert to lowercase
            cleaned_text = cleaned_text.lower()
            
            # 6. Normalize all whitespace (newlines, tabs, multiple spaces) to a single space
            cleaned_text = self.whitespace_pattern.sub(' ', cleaned_text).strip()
            
            return cleaned_text
        
        except Exception as e:
            st.warning(f"Error during text preprocessing: {e}")
            return text # Return the original text if cleaning fails

# --- Skill Database Class ---

class SkillDatabase:
    """
    Manages the skill knowledge base loaded from skills.py.
    Provides methods to access, normalize, and categorize skills.
    """
    def __init__(self):
        # 1. Create a flat list of all skills
        self.all_skills = [skill.lower() for category_list in SKILL_CATEGORIES.values() for skill in category_list]
        
        # 2. Create a reverse mapping (skill -> category)
        self.skill_to_category = {}
        for category, skills_list in SKILL_CATEGORIES.items():
            for skill in skills_list:
                self.skill_to_category[skill.lower()] = category
                
        # 3. Create a mapping for abbreviations
        self.abbreviations = {k.lower(): v.lower() for k, v in ABBREVIATIONS.items()}
        
        # 4. Add abbreviations to the all_skills list if they aren't already
        self.all_skills.extend(self.abbreviations.keys())
        self.all_skills = list(set(self.all_skills)) # Make unique
        
        # 5. Add normalized abbreviation values to the skill-to-category map
        for abbr, full_skill in self.abbreviations.items():
            if full_skill in self.skill_to_category:
                self.skill_to_category[abbr] = self.skill_to_category[full_skill]

    def get_all_skills(self) -> List[str]:
        """Returns the flat, unique list of all skill keywords."""
        return self.all_skills
    
    def normalize_skill(self, skill: str) -> str:
        """Returns the full skill name if the input is an abbreviation."""
        return self.abbreviations.get(skill.lower(), skill.lower())

    def get_category(self, skill: str) -> str:
        """Returns the category for a given normalized skill."""
        return self.skill_to_category.get(skill.lower(), 'uncategorized')

# --- Skill Extractor Class ---

class SkillExtractor:
    """
    Extracts skills using multiple methods based on user toggles.
    Can now use a custom-trained NER model.
    """
    def __init__(self, 
                 spacy_model, 
                 skill_database: SkillDatabase, 
                 custom_ner_model=None): # <-- NEW: Accept the custom model
        """
        Initializes the SkillExtractor.
        
        Args:
            spacy_model: The loaded base spaCy model (en_core_web_md).
            skill_database: The initialized SkillDatabase.
            custom_ner_model: A trained spaCy model for custom "SKILL" NER (optional).
        """
        self.nlp = spacy_model
        self.skill_db = skill_database
        self.custom_ner_model = custom_ner_model # <-- NEW: Store the custom model
        
        # Create a set of all normalized skill names for fast lookup
        self.all_skills_set = set(
            skill_database.normalize_skill(skill)
            for category_list in SKILL_CATEGORIES.values()
            for skill in category_list
        )
        self.all_skills_set.update(skill_database.abbreviations.values())
        
        # Customize stop words
        self.nlp.Defaults.stop_words -= {"c", "r", "go", "d"}

    def extract(self, 
                cleaned_text: str, 
                use_keywords: bool = True, 
                use_noun_chunks: bool = True, 
                use_custom_ner: bool = False
                ) -> Dict[str, Dict[str, Any]]:
        """
        Main extraction pipeline.
        """
        doc = self.nlp(cleaned_text) # Use base model for keywords/chunks
        found_skills_map = defaultdict(lambda: {"count": 0, "sentences": set()})
        all_skill_matches = set()
        
        # --- Run selected extraction methods ---
        if use_keywords:
            all_skill_matches.update(self._extract_with_keywords(doc))
            
        if use_noun_chunks:
            all_skill_matches.update(self._extract_with_noun_chunks(doc))
            
        # --- Custom NER Logic ---
        if use_custom_ner:
            if self.custom_ner_model:
                # Use the *custom* model to process the text
                custom_doc = self.custom_ner_model(cleaned_text)
                all_skill_matches.update(self._extract_with_custom_ner(custom_doc))
            else:
                # This message will appear if the toggle is on but no model is loaded
                st.warning("Custom NER model selected, but no model is trained or loaded.")

        # --- Aggregate counts and sentences ---
        for (skill_text, sentence, confidence) in all_skill_matches:
            normalized_skill = self.skill_db.normalize_skill(skill_text)
            
            # Store the highest confidence score for a given skill
            current_confidence = found_skills_map[normalized_skill].get("confidence", 0.0)
            if confidence > current_confidence:
                found_skills_map[normalized_skill]["confidence"] = confidence

            found_skills_map[normalized_skill]["count"] += 1
            found_skills_map[normalized_skill]["sentences"].add(sentence.strip())

        # --- Finalize the structured data ---
        final_skills_data = {}
        for norm_skill, data in found_skills_map.items():
            final_skills_data[norm_skill] = {
                "count": data["count"],
                "sentences": list(data["sentences"]),
                "category": self.skill_db.get_category(norm_skill) if norm_skill in self.all_skills_set else "newly_discovered",
                "normalized": norm_skill,
                "confidence": data.get("confidence", 0.90) # Use found confidence, default to 0.90
            }
        
        return final_skills_data

    def _extract_with_keywords(self, doc) -> Set[tuple[str, str, float]]:
        """
        Method 1: Finds skills by matching individual tokens.
        Returns: Set of (skill_text, sentence, confidence_score)
        """
        matches = set()
        for token in doc:
            if not token.is_stop or token.lower_ in self.all_skills_set:
                if token.lower_ in self.all_skills_set:
                    # Confidence for keyword match is high
                    matches.add((token.text, token.sent.text, 0.95)) 
        return matches

    def _extract_with_noun_chunks(self, doc) -> Set[tuple[str, str, float]]:
        """
        Method 2: Finds skills by matching compound nouns / noun chunks.
        Returns: Set of (skill_text, sentence, confidence_score)
        """
        matches = set()
        for chunk in doc.noun_chunks:
            chunk_text = chunk.text.lower().strip()
            if chunk_text in self.all_skills_set:
                # Confidence for noun chunk match is high
                matches.add((chunk.text, chunk.sent.text, 0.90))
        return matches

    # --- Functional Custom NER Extractor ---
    def _extract_with_custom_ner(self, custom_doc) -> Set[tuple[str, str, float]]:
        """
        Method 3: Finds skills using the custom-trained NER model.
        Returns: Set of (skill_text, sentence, confidence_score)
        """
        matches = set()
        for ent in custom_doc.ents:
            if ent.label_ == "SKILL":
                # Use a very high confidence for custom NER matches
                confidence = 0.99 
                matches.add((ent.text, ent.sent.text, confidence))
        return matches
    
# --- Custom NER Trainer Class ---
class CustomNERTrainer:
    """
    Handles the training of a custom spaCy NER model to detect "SKILL" entities.
    """
    def __init__(self, output_dir: str = "custom_skill_ner_model"):
        """
        Initializes the trainer.
        
        Args:
            output_dir (str): Directory where the trained model will be saved.
        """
        self.output_dir = output_dir
        self.nlp = None # This will hold the trained model
        # Ensure the output directory exists
        if not os.path.exists(self.output_dir):
            os.makedirs(self.output_dir)

    def train_model(self, 
                    training_data: List[tuple], 
                    n_iter: int = 30, 
                    dropout: float = 0.5):
        """
        Trains a new custom NER model from a blank spaCy model.
        
        Args:
            training_data: Data from training_data.py (e.g., [("text", {"entities": ...})])
            n_iter (int): Number of training iterations.
            dropout (float): Dropout rate for training.
        """
        if not training_data:
            st.error("No training data provided. Please create 'training_data.py'.")
            return

        # Create a new, blank English model
        nlp = spacy.blank("en")
        
        # This component finds sentence boundaries, which is required for ent.sent.text
        nlp.add_pipe("sentencizer")

        # Create the NER pipeline component and add it to the model
        if "ner" not in nlp.pipe_names:
            ner = nlp.add_pipe("ner", last=True)
        else:
            ner = nlp.get_pipe("ner")
            
        # Add our custom "SKILL" label to the NER component
        ner.add_label("SKILL")

        # Get names of other pipes to disable them during training
        pipe_exceptions = ["ner", "trf_wordpiecer", "trf_tok2vec"]
        unaffected_pipes = [pipe for pipe in nlp.pipe_names if pipe not in pipe_exceptions]
        
        # --- The Training Loop ---
        st.info(f"Starting training for {n_iter} iterations...")
        optimizer = nlp.begin_training()
        
        # Create a progress bar in Streamlit
        progress_bar = st.progress(0, text="Training in progress...")
        loss_history = []
        
        with nlp.disable_pipes(*unaffected_pipes):
            for iteration in range(n_iter):
                random.shuffle(training_data) # Shuffle data each iteration
                losses = {}
                
                # Batch up the examples
                batches = minibatch(training_data, size=compounding(4.0, 32.0, 1.001))
                for batch in batches:
                    examples = []
                    for text, annotations in batch:
                        try:
                            # Create an Example object
                            doc = nlp.make_doc(text)
                            example = Example.from_dict(doc, annotations)
                            examples.append(example)
                        except Exception as e:
                            st.warning(f"Skipping problematic training example: {text[:50]}... Error: {e}")
                    
                    # Update the model
                    if examples:
                        nlp.update(examples, drop=dropout, sgd=optimizer, losses=losses)
                
                loss = losses.get('ner', 0.0)
                loss_history.append(loss)
                
                # Update progress bar
                progress_bar.progress((iteration + 1) / n_iter, text=f"Iteration {iteration + 1}/{n_iter} | Loss: {loss:.4f}")
        
        progress_bar.empty() # Remove progress bar
        st.success("✅ Training complete!")
        
        # Save the trained model to disk
        nlp.to_disk(self.output_dir)
        st.success(f"Model saved to folder: {self.output_dir}")
        self.nlp = nlp # Store the newly trained model in the class
        
        # Display a loss chart
        st.subheader("Training Loss")
        st.line_chart(pd.DataFrame(loss_history, columns=["NER Loss"]))

# --- Skill Visualizer Class ---
class SkillVisualizer:
    """Handles creating visualizations for extracted skill data and comparison charts."""

    def __init__(self, skill_database: SkillDatabase):
        self.skill_db = skill_database

    def generate_wordcloud(self, skills_data: Dict[str, Dict[str, Any]]) -> plt.Figure:
        frequencies = {skill: data["count"] for skill, data in skills_data.items()}
        if not frequencies:
            fig, ax = plt.subplots()
            ax.text(0.5, 0.5, "No Skills Found", horizontalalignment='center', verticalalignment='center')
            ax.axis('off')
            return fig
        wc = WordCloud(
            background_color="white", width=800, height=400,
            max_words=100, colormap='viridis', prefer_horizontal=0.9
        ).generate_from_frequencies(frequencies)
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.imshow(wc, interpolation="bilinear")
        ax.axis('off')
        return fig

    def generate_confidence_histogram(self, skills_data: Dict[str, Dict[str, Any]]) -> go.Figure:
        confidences = [data.get("confidence", 1.0) for data in skills_data.values()]
        if not confidences:
            fig = go.Figure()
            fig.add_annotation(text="No confidence data", x=0.5, y=0.5, showarrow=False)
            fig.update_xaxes(showticklabels=False)
            fig.update_yaxes(showticklabels=False)
            return fig
        bins = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
        hist_vals, bin_edges = np.histogram(confidences, bins=bins)
        labels = [f"{bin_edges[i]:.1f}-{bin_edges[i+1]:.1f}" for i in range(len(bin_edges)-1)]
        fig = go.Figure(data=[go.Bar(x=labels, y=hist_vals, text=hist_vals, textposition='auto')])
        fig.update_layout(
            title="Confidence Distribution",
            xaxis_title="Confidence Range",
            yaxis_title="Number of Skills",
            margin=dict(l=20, r=20, t=40, b=20),
            height=250
        )
        return fig

    def highlight_skills_in_text(self, text: str, skills_data: Dict[str, Dict[str, Any]]) -> str:
        """Return HTML with highlighted skills in the text."""
        highlighted_text = html.escape(text)
        skill_names_sorted = sorted(skills_data.keys(), key=len, reverse=True)
        for skill in skill_names_sorted:
            try:
                pattern = r'\b(' + re.escape(skill) + r')\b'
                replacement = (
                    r'<mark style="background-color: #f0e68c; padding: 2px; '
                    r'border-radius: 3px; font-weight: 600;">\1</mark>'
                )
                highlighted_text = re.sub(pattern, replacement, highlighted_text, flags=re.IGNORECASE)
            except re.error:
                pass
        return f'<pre style="white-space: pre-wrap; word-wrap: break-word; background-color: #f8f9fa; padding: 10px; border-radius: 5px;">{highlighted_text}</pre>'

    def display_grouped_skills(self, skills_data: Dict[str, Dict[str, Any]], confidence_threshold: float = 0.0):
        if not skills_data:
            st.info("No skills found in this document.")
            return
        categorized_skills = defaultdict(list)
        for skill, data in skills_data.items():
            if data.get("confidence", 1.0) >= confidence_threshold:
                category_key = data.get("category", "other")
                categorized_skills[category_key].append(data)
        display_map = {
            'technical_skills': '🧠 Technical Skills',
            'tools_frameworks': '🛠️ Tools & Frameworks',
            'certifications': '🎓 Certifications',
            'soft_skills': '💬 Soft Skills',
            'other': 'Other'
        }
        for category_key, category_name in display_map.items():
            skill_list = categorized_skills.get(category_key, [])
            if skill_list:
                with st.expander(f"{category_name} ({len(skill_list)} skills)"):
                    for data in skill_list:
                        st.markdown(f"**{data['normalized']}** (Found: {data['count']})")
                        if data["sentences"]:
                            st.caption(f"Context: \"...{data['sentences'][0]}...\"")
                        conf_score = data.get("confidence", 1.0)
                        st.progress(conf_score, text=f"Confidence: {conf_score:.0%}")

    def _update_chart_theme(self, fig, title):
        fig.update_layout(
            title=title,
            template="plotly_white",
            font=dict(family="Segoe UI", size=14, color="#1b4332"),
            title_font=dict(size=20, color="#2d6a4f", family="Segoe UI"),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="#f8fcf9",
            margin=dict(l=40, r=40, t=60, b=40),
            coloraxis_colorbar=dict(title="Similarity", tickfont=dict(color="#1b4332")),
        )
        return fig

    def create_radar_chart(self, radar_data):
        categories = list(radar_data['jd'].keys())
        fig = go.Figure()
        fig.add_trace(go.Scatterpolar(
            r=list(radar_data['jd'].values()),
            theta=categories,
            fill='toself',
            name='Job Description',
            line_color="#2d6a4f"
        ))
        fig.add_trace(go.Scatterpolar(
            r=list(radar_data['resume'].values()),
            theta=categories,
            fill='toself',
            name='Resume',
            line_color="#74c69d"
        ))
        fig.update_traces(fill='toself', opacity=0.6)
        fig = self._update_chart_theme(fig, "Skill Category Comparison (Radar Chart)")
        return fig

    def create_similarity_heatmap(self, sim_matrix, jd_skills, resume_skills, evidence_map):
        fig = px.imshow(
            sim_matrix,
            x=resume_skills,
            y=jd_skills,
            color_continuous_scale="Greens",
            title="Skill Similarity Heatmap",
            labels=dict(x="Resume Skills", y="JD Skills", color="Cosine Similarity")
        )
        fig.update_xaxes(side="top", tickangle=45)
        return self._update_chart_theme(fig, "Skill Similarity Heatmap")

    def create_missing_bar_chart(self, missing_list):
        skills = [m["skill"] for m in missing_list]
        scores = [m.get("similarity", 0.0) for m in missing_list]
        fig = go.Figure([go.Bar(
            x=skills, y=scores,
            marker_color="#52b788"
        )])
        fig.update_layout(
            title="Top Missing or Low-Match Skills",
            xaxis_title="Skills",
            yaxis_title="Similarity Score",
            template="plotly_white",
            plot_bgcolor="#f8fcf9"
        )
        return self._update_chart_theme(fig, "Top Missing Skills")


# --- Visualization & Export Dashboard ----------------------

class DashboardManager:
    """Handles interactive dashboard view and export utilities with enhanced summaries & visuals."""

    def __init__(self, visualizer: SkillVisualizer, skill_db: SkillDatabase):
        self.visualizer = visualizer
        self.skill_db = skill_db

    # ---------------- PDF Export -----------------
    def export_pdf(self, analysis: dict, radar_fig, heatmap_fig, gaps_table: pd.DataFrame):
        """Generate a structured multi-page PDF report with radar, heatmap, and skill gap details."""
        try:
            tmp_file = tempfile.NamedTemporaryFile(delete=False, suffix=".pdf")
            doc = SimpleDocTemplate(tmp_file.name, pagesize=A4)
            styles = getSampleStyleSheet()
            elems = []

            # ---------------------------------------------------------
            # 🧩 PAGE 1: OVERVIEW SUMMARY
            # ---------------------------------------------------------
            elems.append(Paragraph("<b>SkillGapAI — Resume vs Job Summary Report</b>", styles["Title"]))
            elems.append(Paragraph(datetime.datetime.now().strftime("%B %d, %Y — %I:%M %p"), styles["Normal"]))
            elems.append(Spacer(1, 10))

            # Basic Info
            resume_name = st.session_state.get("resume_filename", "Resume File")
            jd_name = st.session_state.get("jd_filename", "Job Description File")
            elems.append(Paragraph(f"<b>Files:</b> {resume_name} vs {jd_name}", styles["Normal"]))
            elems.append(Spacer(1, 12))

            # Overall Match Summary
            total_jd = len(analysis["jd_unique"])
            total_resume = len(analysis["resume_unique"])
            matched = sum(1 for g in analysis["gaps_sorted"] if g["similarity"] >= 0.8)
            partial = sum(1 for g in analysis["gaps_sorted"] if 0.5 <= g["similarity"] < 0.8)
            missing = total_jd - matched - partial
            overall_match = analysis.get("overall_match", 0.0) * 100

            summary_data = [
                ["Overall Match %", f"{overall_match:.1f}%"],
                ["JD Skills", total_jd],
                ["Resume Skills", total_resume],
                ["Matched", matched],
                ["Partial Matches", partial],
                ["Missing Skills", missing],
            ]
            summary_table = Table(summary_data, colWidths=[200, 150])
            summary_table.setStyle(TableStyle([
                ("BACKGROUND", (0, 0), (-1, 0), colors.lightgrey),
                ("BOX", (0, 0), (-1, -1), 0.5, colors.grey),
                ("GRID", (0, 0), (-1, -1), 0.25, colors.grey),
            ]))
            elems.append(summary_table)
            elems.append(Spacer(1, 12))

            # Radar Chart
            radar_buf = io.BytesIO()
            radar_fig.write_image(radar_buf, format="png")
            radar_buf.seek(0)
            elems.append(Image(radar_buf, width=400, height=300))
            elems.append(Spacer(1, 12))

            # Top 5 High Priority Gaps
            elems.append(Paragraph("<b>Top 5 Skill Gaps (High Priority)</b>", styles["Heading2"]))
            top5 = gaps_table.head(5)
            data = [["Skill", "Similarity", "Importance", "Priority"]]
            for _, row in top5.iterrows():
                data.append([
                    row["jd_skill"], f"{row['similarity']:.2f}",
                    f"{row['importance']:.2f}", f"{row['priority']:.2f}"
                ])
            t = Table(data, colWidths=[150, 60, 60, 60])
            t.setStyle(TableStyle([
                ("BACKGROUND", (0, 0), (-1, 0), colors.lightgrey),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
            ]))
            elems.append(t)
            elems.append(Spacer(1, 12))

            # Learning Path Recommendations
            elems.append(Paragraph("<b>🎯 Recommended Learning Paths</b>", styles["Heading2"]))
            rec_data = [["Skill", "Recommended Action", "Resources"]]
            for g in analysis["gaps_sorted"][:5]:
                action = "Take online course" if g["similarity"] < 0.6 else "Refine skill"
                resources = f"https://www.google.com/search?q={g['skill']}+course"
                rec_data.append([g["skill"], action, resources])
            rec_table = Table(rec_data, colWidths=[140, 140, 200])
            rec_table.setStyle(TableStyle([
                ("GRID", (0, 0), (-1, -1), 0.25, colors.grey),
            ]))
            elems.append(rec_table)
            elems.append(Spacer(1, 20))

            elems.append(PageBreak())

            # ---------------------------------------------------------
            # 🧩 PAGE 2: HEATMAP + EXPLANATION
            # ---------------------------------------------------------
            elems.append(Paragraph("<b>Skill Similarity Heatmap</b>", styles["Heading2"]))
            heat_buf = io.BytesIO()
            heatmap_fig.write_image(heat_buf, format="png")
            heat_buf.seek(0)
            elems.append(Image(heat_buf, width=400, height=300))
            elems.append(Spacer(1, 10))
            elems.append(Paragraph(
                "The heatmap visualizes similarity between each job description skill (rows) "
                "and resume skill (columns). Darker cells indicate stronger alignment between "
                "skills. This helps identify clusters of well-matched versus missing skills.",
                styles["Normal"]
            ))
            elems.append(PageBreak())

            # ---------------------------------------------------------
            # 🧩 PAGE 3+: DETAILED MATCH TABLE
            # ---------------------------------------------------------
            elems.append(Paragraph("<b>Detailed Skill Gap Table with Evidence</b>", styles["Heading2"]))
            detail_data = [["JD Skill", "Best Resume Match", "Similarity", "Importance", "Evidence"]]
            for _, row in gaps_table.iterrows():
                evidence = row.get("evidence", "")[:80] + "..."
                detail_data.append([
                    row["jd_skill"],
                    row["best_resume_skill"],
                    f"{row['similarity']:.2f}",
                    f"{row['importance']:.2f}",
                    evidence
                ])
            detail_table = Table(detail_data, colWidths=[110, 110, 60, 60, 130])
            detail_table.setStyle(TableStyle([
                ("GRID", (0, 0), (-1, -1), 0.25, colors.grey),
                ("BACKGROUND", (0, 0), (-1, 0), colors.lightgrey),
            ]))
            elems.append(detail_table)

            # Build PDF
            doc.build(elems)
            return tmp_file.name

        except Exception as e:
            st.error(f"PDF generation failed: {e}")
            return None

    # ---------------- CSV Export -----------------
    def export_csv(self, gaps_table: pd.DataFrame):
        csv_buf = io.BytesIO()
        gaps_table.to_csv(csv_buf, index=False)
        st.download_button(
            label="💾 Download CSV",
            data=csv_buf.getvalue(),
            file_name="skillgapai_analysis.csv",
            mime="text/csv"
        )

    # ---------------- Dashboard Tabs -----------------
    def display_dashboard(
        self,
        analysis: dict,
        radar_fig,
        heatmap_fig,
        gaps_df: pd.DataFrame,
        tab_dash,
        tab_docs,
        tab_skills,
        tab_gap,
        tab_export
    ):
        """Enhanced dashboard view with persistent top navigation tabs."""

        # --- Dashboard Overview Tab ---
        with tab_dash:
            st.subheader("📊 Summary Overview")

            total_jd = len(analysis["jd_unique"])
            total_resume = len(analysis["resume_unique"])
            matched = sum(1 for g in analysis["gaps_sorted"] if g["similarity"] >= 0.8)
            partial = sum(1 for g in analysis["gaps_sorted"] if 0.5 <= g["similarity"] < 0.8)
            missing = total_jd - matched - partial
            match_percent = analysis.get("overall_match", 0.0) * 100

            # Summary Metrics
            c1, c2, c3, c4, c5, c6 = st.columns(6)
            c1.metric("Resume Skills", total_resume)
            c2.metric("JD Skills", total_jd)
            c3.metric("Matched", matched)
            c4.metric("Partial", partial)
            c5.metric("Missing", missing)
            c6.metric("Match %", f"{match_percent:.1f}%")

            # Pie Chart of Skill Match Distribution
            pie_data = pd.DataFrame({
                "Category": ["Matched", "Partial", "Missing"],
                "Count": [matched, partial, missing]
            })
            fig_pie = px.pie(pie_data, names="Category", values="Count",
                            title="Skill Match Distribution",
                            color_discrete_sequence=px.colors.qualitative.Pastel)
            st.plotly_chart(fig_pie, use_container_width=True)

            # --- Learning Path Recommendations ---
            st.subheader("🎯 Learning Path Recommendations")
            recommendations = []
            for g in analysis["gaps_sorted"][:10]:
                sim = g["similarity"]
                action = "🎓 Take an online course" if sim < 0.6 else "🧩 Refine or practice this skill"
                resources = f"[Search Resources](https://www.google.com/search?q={g['skill']}+course)"
                recommendations.append({
                    "Skill": g["skill"],
                    "Importance": round(g["importance"], 2),
                    "Recommended Action": action,
                    "Resources": resources
                })
            if recommendations:
                st.dataframe(pd.DataFrame(recommendations))
            else:
                st.info("No learning recommendations — great job! All key skills matched.")

            # --- Reset Analysis Button ---
            if st.button("🔁 Reset Analysis"):
                for k in list(st.session_state.keys()):
                    del st.session_state[k]
                st.success("Session reset successfully. Please rerun the app.")
                st.stop()

        # --- Documents Tab ---
        with tab_docs:
            st.subheader("📄 Document Summary")
            resume_stats = st.session_state.get("resume_stats", {})
            jd_stats = st.session_state.get("jd_stats", {})

            if resume_stats or jd_stats:
                cols = st.columns(2)
                with cols[0]:
                    st.markdown("**Resume File Summary:**")
                    if resume_stats:
                        st.write(resume_stats)
                    else:
                        st.info("No resume uploaded.")
                with cols[1]:
                    st.markdown("**Job Description File Summary:**")
                    if jd_stats:
                        st.write(jd_stats)
                    else:
                        st.info("No JD uploaded.")
            else:
                st.info("Upload files first to see summary details.")

        # --- Skills Extracted Tab ---
        with tab_skills:
            st.subheader("🧠 Extracted Skills Overview")
            resume_skills = analysis.get("resume_unique", [])
            jd_skills = analysis.get("jd_unique", [])
            st.write(f"**Resume Skills Found:** {len(resume_skills)}")
            st.write(f"**JD Skills Found:** {len(jd_skills)}")

            if len(resume_skills) or len(jd_skills):
                col1, col2 = st.columns(2)
                with col1:
                    st.write("**Resume Skills:**")
                    st.write(", ".join(resume_skills[:50]))
                with col2:
                    st.write("**JD Skills:**")
                    st.write(", ".join(jd_skills[:50]))
            else:
                st.info("No skills extracted yet.")

        # --- Skill Gap Tab ---
        with tab_gap:
            st.subheader("⚖️ Skill Gap Visualizations")
            st.plotly_chart(radar_fig, use_container_width=True)
            st.plotly_chart(heatmap_fig, use_container_width=True)
            st.dataframe(gaps_df, use_container_width=True)

        # --- Reports / Export Tab ---
        with tab_export:
            st.subheader("🧾 Report Preview & Export Options")
            st.write("Preview of your top 10 prioritized skill gaps:")
            st.dataframe(gaps_df.head(10), use_container_width=True)

            pdf_path = self.export_pdf(analysis, radar_fig, heatmap_fig, gaps_df)
            if pdf_path:
                with open(pdf_path, "rb") as f:
                    st.download_button("📘 Download Full PDF Report", f, file_name="SkillGapAI_Report.pdf")
            self.export_csv(gaps_df)

#------- Skill Gap Analyzer class-----------------------
class SkillGapAnalyzer:
    """
    Performs embedding + similarity comparisons between JD skills and Resume skills.
    Caches embeddings in st.session_state to avoid repeated re-encoding.
    """
    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        try:
            self.model_name = model_name
            # cache model in session_state for re-use
            if 'sbert_model' not in st.session_state:
                st.session_state['sbert_model'] = SentenceTransformer(model_name)
            self.model: SentenceTransformer = st.session_state['sbert_model']
        except Exception as e:
            st.error(f"Failed to load embedding model {model_name}: {e}")
            raise

    @staticmethod
    def _dedupe_skills(skills: List[str], threshold: int = 90) -> List[str]:
        """
        Deduplicate near-duplicate strings using fuzzy matching (fuzz.partial_ratio).
        Returns a reduced list preserving original order (first occurrence kept).
        """
        unique = []
        for s in skills:
            s_norm = s.strip().lower()
            found = False
            for u in unique:
                if fuzz.partial_ratio(s_norm, u.lower()) >= threshold:
                    found = True
                    break
            if not found:
                unique.append(s)
        return unique

    def _embed_list(self, items: List[str]) -> np.ndarray:
        """
        Embeds a list of strings and caches embeddings per model_name in session_state.
        """
        cache_key = f"emb_{self.model_name}"
        if cache_key not in st.session_state:
            st.session_state[cache_key] = {}
        cache = st.session_state[cache_key]

        embeddings = []
        to_compute = []
        for item in items:
            if item in cache:
                embeddings.append(cache[item])
            else:
                to_compute.append(item)
                embeddings.append(None)

        if to_compute:
            new_embs = self.model.encode(to_compute, convert_to_numpy=True, show_progress_bar=False)
            idx = 0
            for i, item in enumerate(items):
                if embeddings[i] is None:
                    emb = new_embs[idx]
                    cache[item] = emb
                    embeddings[i] = emb
                    idx += 1
        return np.vstack(embeddings)

    def analyze(
        self,
        jd_skills: List[str],
        resume_skills: List[str],
        jd_skill_sentences: Dict[str, List[str]] = None,
        normalize_lower: bool = True,
        similarity_threshold: float = 0.6,
        importance_weighting: str = "frequency"
    ) -> Dict[str, Any]:
        """
        Main method.
        - jd_skills: list of JD skill strings (raw)
        - resume_skills: list of resume skill strings (raw)
        - jd_skill_sentences: optional dict mapping jd_skill -> example sentences from JD (for evidence)
        """

        if normalize_lower:
            jd_skills_proc = [s.lower().strip() for s in jd_skills]
            resume_skills_proc = [s.lower().strip() for s in resume_skills]
        else:
            jd_skills_proc = [s.strip() for s in jd_skills]
            resume_skills_proc = [s.strip() for s in resume_skills]

        jd_unique = self._dedupe_skills(jd_skills_proc)
        resume_unique = self._dedupe_skills(resume_skills_proc)

        if not jd_unique:
            return {"error": "No JD skills provided."}
        if not resume_unique:
            resume_unique = []

        jd_emb = self._embed_list(jd_unique)
        res_emb = self._embed_list(resume_unique) if resume_unique else np.zeros((0, jd_emb.shape[1]))

        sim_matrix = np.zeros((len(jd_unique), len(resume_unique))) if resume_unique else np.zeros((len(jd_unique), 0))
        if resume_unique:
            sim_matrix = cosine_similarity(jd_emb, res_emb)

        best_matches = []
        similarities = []  
        for i, jd in enumerate(jd_unique):
            if resume_unique:
                jrow = sim_matrix[i, :]
                best_idx = int(np.argmax(jrow))
                best_score = float(jrow[best_idx])
                best_skill = resume_unique[best_idx]
                similarities.append(best_score)  
                evidence = ""
                if jd_skill_sentences and jd in jd_skill_sentences:
                    evidence = jd_skill_sentences[jd][0]
            else:
                best_idx, best_score, best_skill, evidence = None, 0.0, None, ""
                similarities.append(0.0)

            best_matches.append({
                "jd_skill": jd,
                "best_resume_skill": best_skill,
                "similarity": best_score,
                "best_resume_index": best_idx,
                "evidence": evidence
            })

        importance = {}
        if jd_skill_sentences:
            for jd in jd_unique:
                importance[jd] = len(jd_skill_sentences.get(jd, []))
        else:
            for jd in jd_unique:
                importance[jd] = 1.0

        max_imp = max(importance.values()) if importance else 1.0
        for k in importance:
            importance[k] = importance[k] / max_imp if max_imp > 0 else 0.0

        total_weight = sum(importance.values()) if importance else len(jd_unique)
        weighted_sum = sum(importance[jd_unique[i]] * best_matches[i]['similarity'] for i in range(len(jd_unique)))
        overall_match = float(weighted_sum / total_weight) if total_weight > 0 else 0.0  

        # Gaps
        gaps = []
        for i, bm in enumerate(best_matches):
            jd = jd_unique[i]
            sim = bm['similarity']
            imp = importance.get(jd, 0.0)
            priority = imp * (1 - sim)
            gaps.append({
                "skill": jd,
                "similarity": sim,
                "importance": imp,
                "priority": priority,
                "best_resume_skill": bm['best_resume_skill'] or "",
                "evidence": bm.get('evidence', "")
            })
        gaps_sorted = sorted(gaps, key=lambda x: x['priority'], reverse=True)

        evidence_map = {}
        if resume_unique:
            for i, jd in enumerate(jd_unique):
                for j, rs in enumerate(resume_unique):
                    evidence_map[(i, j)] = ""

        result = {
            "jd_unique": jd_unique,
            "resume_unique": resume_unique,
            "sim_matrix": sim_matrix,
            "best_matches": best_matches,
            "importance": importance,
            "overall_match": overall_match,
            "gaps_sorted": gaps_sorted,
            "evidence_map": evidence_map
        }
        return result
    
# --- Session State Initialization ---
def init_session_state():
    """
    Initializes all necessary keys in Streamlit's session state
    to prevent errors and store data across reruns.
    """
    # Keys for Step 1: Input & Preprocessing
    if 'resume_raw' not in st.session_state:
        st.session_state.resume_raw = ""
    if 'resume_cleaned' not in st.session_state:
        st.session_state.resume_cleaned = ""
    if 'jd_raw' not in st.session_state:
        st.session_state.jd_raw = ""
    if 'jd_cleaned' not in st.session_state:
        st.session_state.jd_cleaned = ""
    
    # Keys for Step 2: Extraction Results
    if 'resume_skills_data' not in st.session_state:
        st.session_state.resume_skills_data = None # Will store the dict from extractor
    if 'jd_skills_data' not in st.session_state:
        st.session_state.jd_skills_data = None # Will store the dict from extractor
    
    # Flag to control display of results
    if 'analysis_run' not in st.session_state:
        st.session_state.analysis_run = False


# --- Main Application UI ---
def main():
    # --- App Title and Background Animation ---
    st.markdown("""
        <style>
            /* Animated Light Blue Gradient Background */
            [data-testid="stAppViewContainer"] {
                background: linear-gradient(270deg, #002b80, #0059b3, #0099ff, #66ccff);
                background-size: 600% 600%;
                animation: gradientFlow 18s ease infinite;
                color: white !important;
            }
            @keyframes gradientFlow {
                0% { background-position: 0% 50%; }
                50% { background-position: 100% 50%; }
                100% { background-position: 0% 50%; }
            }

            /* Sidebar Styling */
            [data-testid="stSidebar"] {
                background-color: rgba(0, 30, 60, 0.95);
                color: white !important;
            }
            [data-testid="stSidebar"] * {
                color: white !important;
            }

            /* Main Content Area */
            [data-testid="stAppViewBlockContainer"] {
                color: white !important;
            }

            /* Title Block */
            .title-block {
                background: rgba(255, 255, 255, 0.15);
                padding: 20px 30px;
                border-radius: 20px;
                backdrop-filter: blur(10px);
                border: 1px solid rgba(255, 255, 255, 0.3);
                box-shadow: 0 4px 10px rgba(0, 0, 0, 0.3);
                text-align: center;
                margin-bottom: 25px;
            }

            .main-title {
                font-size: 2.6rem;
                font-weight: 700;
                color: #ffffff;
                margin-bottom: 0;
                text-shadow: 2px 2px 8px #003366;
            }
            .subtitle {
                font-size: 1.1rem;
                color: #e0f7ff;
                margin-top: 5px;
                font-style: italic;
            }

            /* Navigation Tabs */
            .nav-tabs {
                display: flex;
                justify-content: center;
                align-items: center;
                gap: 20px;
                margin-bottom: 25px;
                flex-wrap: wrap;
            }
            .nav-tabs a {
                text-decoration: none;
                color: white;
                background-color: rgba(255, 255, 255, 0.2);
                padding: 10px 18px;
                border-radius: 10px;
                font-weight: 600;
                box-shadow: 0 2px 5px rgba(0,0,0,0.25);
                transition: all 0.3s ease-in-out;
                border: 1px solid rgba(255,255,255,0.3);
            }
            .nav-tabs a:hover {
                background-color: #1e90ff;
                color: white;
                transform: scale(1.05);
            }

            /* Dataframes, Charts, Metrics */
            .stDataFrame, .stMetric, .stPlotlyChart {
                background-color: rgba(255, 255, 255, 0.1);
                border-radius: 12px;
                padding: 10px;
                color: white !important;
                backdrop-filter: blur(6px);
            }

            /* Headings */
            h2, h3, h4 {
                color: #e6f7ff !important;
                text-shadow: 1px 1px 2px #002244;
            }

            /* Buttons */
            div.stButton>button {
                background-color: #1e90ff;
                color: white;
                font-weight: 600;
                border-radius: 8px;
                border: none;
                transition: all 0.3s ease;
            }
            div.stButton>button:hover {
                background-color: #66ccff;
                transform: scale(1.03);
            }

            /* Section Animation */
            .block-container {
                animation: fadeIn 1s ease-in-out;
            }
            @keyframes fadeIn {
                from { opacity: 0; transform: translateY(10px); }
                to { opacity: 1; transform: translateY(0); }
            }
        </style>
    """, unsafe_allow_html=True)

    # --- Title and Navigation ---
    st.markdown("""
        <div class='title-block'>
            <h1 class='main-title'> SkillGapAI — A Resume Analyzer </h1>
            <p class='subtitle'>Analyze • Compare • Improve — Identify skill gaps with AI precision</p>
        </div>

        <div class='nav-tabs'>
            <a href='#upload'>📂 Upload</a>
            <a href='#skills'>🧠 Extraction</a>
            <a href='#analysis'>⚖️ Gap Analysis</a>
            <a href='#dashboard'>📊 Dashboard</a>
            <a href='#export'>📘 Export</a>
        </div>
    """, unsafe_allow_html=True)

    
    #---------- Load Models, Initialize Classes------------
    
    @st.cache_resource
    def load_custom_ner_model(model_path="custom_skill_ner_model"):
        if os.path.exists(model_path):
            try:
                return spacy.load(model_path)
            except Exception as e:
                st.error(f"Failed to load custom NER model: {e}")
                return None
        return None

    custom_ner_model = load_custom_ner_model()

    parser = FileParser()
    preprocessor = TextPreprocessor()
    skill_db = SkillDatabase()
    extractor = SkillExtractor(nlp, skill_db, custom_ner_model=custom_ner_model)
    visualizer = SkillVisualizer(skill_db)
    trainer = CustomNERTrainer()
    dashboard = DashboardManager(visualizer, skill_db)

    # --- SIDEBAR: Full Workflow Controls ---
    with st.sidebar:
        st.header("📊 Workflow Progress")

        steps = {
            "Upload Documents": st.session_state.get("resume_raw") and st.session_state.get("jd_raw"),
            "Skill Extraction": st.session_state.get("step_extracted"),
            "Skill Gap Analysis": st.session_state.get("step_gap_done", False),
            "Visualizations": st.session_state.get("step_viz_done", False)
        }

        icons = ["📂", "🧠", "⚖️", "📈"]
        for i, (label, done) in enumerate(steps.items()):
            st.markdown(f"{icons[i]} {'✅' if done else '◻️'} {label}")

        st.divider()
        st.header("⚙️ Extraction & Model Settings")

        # --- Extraction Toggles ---
        st.subheader("Skill Extraction Options")
        use_keywords = st.toggle("🔤 Keyword Matching", value=True)
        use_noun_chunks = st.toggle("🧩 Noun/Compound Phrases", value=True)
        use_custom_ner = st.toggle(
            "🤖 Custom NER Model",
            value=True if custom_ner_model else False,
            disabled=not custom_ner_model
        )

        confidence_threshold = st.slider(
            "Confidence Filter (≥)",
            0.0, 1.0, 0.0, 0.05
        )

        st.divider()
        st.subheader("Embedding Model Settings (for Skill Gap Analysis)")
        model_choice = st.selectbox(
            "Embedding Model (S-BERT):",
            ["all-MiniLM-L6-v2", "paraphrase-MiniLM-L6-v2", "all-mpnet-base-v2"]
        )
        similarity_threshold = st.slider(
            "Similarity Threshold",
            0.0, 1.0, 0.6, 0.01,
            help="Similarity below this value is considered a gap."
        )

        st.divider()
        with st.expander("🧠 Train Custom NER Model"):
            st.info("Train your own model to detect new skill entities.")
            try:
                from training_data import TRAIN_DATA
                st.write(f"Loaded {len(TRAIN_DATA)} training examples.")
                if st.button("🚀 Train Model"):
                    trainer.train_model(TRAIN_DATA, n_iter=30, dropout=0.5)
                    st.cache_resource.clear()
                    st.info("Training complete! Reloading app...")
                    st.rerun()
            except ImportError:
                st.error("No training_data.py found.")
            except Exception as e:
                st.error(f"Error: {e}")

    # --- Upload & Parse Documents ---
    st.header("📂 Upload Resume & Job Description")
    col_resume, col_jd = st.columns(2)
    document_inputs = [
        {"column": col_resume, "title": "📄 Resume", "key": "resume"},
        {"column": col_jd, "title": "💼 Job Description", "key": "jd"}
    ]

    for doc in document_inputs:
        with doc["column"]:
            st.subheader(doc["title"])
            input_source = st.radio(
                "Input Source:", ["Upload File", "Paste Text"],
                key=f"{doc['key']}_source", horizontal=True
            )

            if input_source == "Upload File":
                uploaded_file = st.file_uploader(
                    f"Upload {doc['title']}",
                    type=["pdf", "docx", "txt"],
                    key=f"{doc['key']}_uploader"
                )
                if uploaded_file:
                    parse_result = parser.parse_file(uploaded_file)
                    if parse_result["status"] == "success":
                        st.session_state[f"{doc['key']}_raw"] = parse_result["raw_text"]
                        st.session_state[f"{doc['key']}_filename"] = parse_result["filename"]
                        st.session_state[f"{doc['key']}_stats"] = parse_result
                        st.success(f"{parse_result['filename']} uploaded successfully ✅")
                        st.info(f"📊 Summary — Type: {parse_result['type']} | Pages: {parse_result['page_count']} | Words: {parse_result['word_count']}")
                    else:
                        st.error(f"Failed to parse: {parse_result['error_message']}")
            else:
                pasted_text = st.text_area("Paste text here:", height=250, key=f"{doc['key']}_paste")
                if pasted_text:
                    st.session_state[f"{doc['key']}_raw"] = pasted_text
                    st.session_state[f"{doc['key']}_filename"] = "Pasted Text"
                    st.session_state[f"{doc['key']}_stats"] = {
                        "filename": "Pasted Text",
                        "type": "Text",
                        "page_count": "N/A",
                        "word_count": len(pasted_text.split()),
                        "status": "success"
                    }

            raw_text = st.session_state.get(f"{doc['key']}_raw")
            if raw_text:
                cleaned_text = preprocessor.clean_text(raw_text)
                st.session_state[f"{doc['key']}_cleaned"] = cleaned_text
                st.info("✅ Document parsed and cleaned. Ready for extraction.")
                st.subheader("Text Preview")

                highlight_html = None
                if st.session_state.get('step_extracted'):
                    extracted_data = st.session_state.get(f"{doc['key']}_skills_data", {})
                    if extracted_data:
                        highlight_html = visualizer.highlight_skills_in_text(
                            st.session_state.get(f"{doc['key']}_cleaned", ""), extracted_data
                        )

                if highlight_html:
                    tab_raw, tab_cleaned, tab_highlight = st.tabs(["Raw Text", "Cleaned Text", "Highlighted Skills"])
                else:
                    tab_raw, tab_cleaned = st.tabs(["Raw Text", "Cleaned Text"])
                    tab_highlight = None

                with tab_raw:
                    st.text_area("Raw Text", raw_text, height=200, disabled=True)
                with tab_cleaned:
                    st.text_area("Cleaned Text", cleaned_text, height=200, disabled=True)
                if tab_highlight:
                    with tab_highlight:
                        st.markdown(highlight_html, unsafe_allow_html=True)
            else:
                st.info(f"Please upload or paste your {doc['title']}.")

    st.divider()
    st.header("🧠 Skill Extraction")
    resume_ready = bool(st.session_state.get('resume_cleaned'))
    jd_ready = bool(st.session_state.get('jd_cleaned'))
    st.write(f"Resume ready: {'✅' if resume_ready else '❌'} | JD ready: {'✅' if jd_ready else '❌'}")

    if 'step_extracted' not in st.session_state:
        st.session_state['step_extracted'] = False

    if st.button("▶️ Run Skill Extraction", type="primary", disabled=not (resume_ready and jd_ready)):
        with st.spinner("Extracting skills..."):
            resume_cleaned = st.session_state.get('resume_cleaned', "")
            jd_cleaned = st.session_state.get('jd_cleaned', "")
            st.session_state.resume_skills_data = extractor.extract(
                resume_cleaned, use_keywords, use_noun_chunks, use_custom_ner
            )
            st.session_state.jd_skills_data = extractor.extract(
                jd_cleaned, use_keywords, use_noun_chunks, use_custom_ner
            )
            st.session_state['step_extracted'] = True
        st.success("✅ Skill extraction complete!")

    if st.session_state.get('step_extracted'):
        st.divider()
        st.header("📋 Extraction Results")
        col1, col2 = st.columns(2)
        with col1:
            st.subheader("Resume Skills")
            data_r = st.session_state.get('resume_skills_data', {})
            if data_r:
                st.plotly_chart(visualizer.generate_confidence_histogram(data_r), use_container_width=True)
                st.pyplot(visualizer.generate_wordcloud(data_r))
                visualizer.display_grouped_skills(data_r, confidence_threshold)
            else:
                st.info("No skills found in Resume.")
        with col2:
            st.subheader("Job Description Skills")
            data_j = st.session_state.get('jd_skills_data', {})
            if data_j:
                st.plotly_chart(visualizer.generate_confidence_histogram(data_j), use_container_width=True)
                st.pyplot(visualizer.generate_wordcloud(data_j))
                visualizer.display_grouped_skills(data_j, confidence_threshold)
            else:
                st.info("No skills found in JD.")

    # --- Skill Gap Analysis ---
    if st.session_state.get('step_extracted'):
        st.divider()
        st.header("⚖️ Skill Gap Analysis")

        if st.button("⚖️ Run Skill Gap Analysis", type="primary"):
            resume_skills_list = list(st.session_state.get('resume_skills_data', {}).keys())
            jd_skills_list = list(st.session_state.get('jd_skills_data', {}).keys())
            jd_skill_sentences = {
                k: v.get('sentences', [])
                for k, v in (st.session_state.get('jd_skills_data') or {}).items()
            }

            analyzer = SkillGapAnalyzer(model_name=model_choice)
            with st.spinner("Computing embeddings and similarities..."):
                analysis = analyzer.analyze(
                    list(st.session_state.jd_skills_data.keys()),
                    list(st.session_state.resume_skills_data.keys()),
                    similarity_threshold=similarity_threshold
                )

            if "error" in analysis:
                st.error(analysis["error"])
            else:
                st.session_state['step_gap_done'] = True
                st.metric("Overall Match % (weighted)", f"{analysis['overall_match']*100:.1f}%")

                st.subheader("Top 3 Missing High-Importance Skills")
                top3 = analysis['gaps_sorted'][:3]
                if top3:
                    for g in top3:
                        st.markdown(f"**{g['skill']}** — importance: {g['importance']:.2f}, similarity: {g['similarity']:.2f}")
                else:
                    st.info("No high-priority gaps found.")

                # --- [Module 4 Update] Replace old visualization section ---
                st.header("📈 Dashboard & Export")

                                # Create dashboard tabs dynamically
                tab_dash, tab_docs, tab_skills, tab_gap, tab_export = st.tabs(
                    ["📊 Dashboard", "📄 Documents", "🧠 Skills Extracted", "⚖️ Gap Analysis", "🧾 Reports / Export"]
                )

                # Prepare gaps DataFrame
                rows = [{
                    "jd_skill": g['skill'],
                    "best_resume_skill": g['best_resume_skill'],
                    "similarity": g['similarity'],
                    "importance": g['importance'],
                    "priority": g['priority'],
                    "category": skill_db.get_category(g['skill'])
                } for g in analysis['gaps_sorted']]
                gaps_df = pd.DataFrame(rows).sort_values(by="priority", ascending=False).reset_index(drop=True)

                # Prepare visuals
                def avg_by_cat(jd_skills, resume_skills):
                    jd_cats, resume_cats = defaultdict(int), defaultdict(int)
                    for s in jd_skills:
                        jd_cats[skill_db.get_category(s)] += 1
                    for s in resume_skills:
                        resume_cats[skill_db.get_category(s)] += 1
                    jd_total = sum(jd_cats.values()) or 1
                    resume_total = sum(resume_cats.values()) or 1
                    jd_norm = {cat: jd_cats[cat] / jd_total for cat in jd_cats}
                    resume_norm = {cat: resume_cats[cat] / resume_total for cat in resume_cats}
                    all_cats = sorted(set(list(jd_norm.keys()) + list(resume_norm.keys())))
                    return {
                        'jd': {cat: jd_norm.get(cat, 0.0) for cat in all_cats},
                        'resume': {cat: resume_norm.get(cat, 0.0) for cat in all_cats}
                    }

                radar_data = avg_by_cat(analysis['jd_unique'], analysis['resume_unique'])
                radar_fig = visualizer.create_radar_chart(radar_data)
                heatmap_fig = visualizer.create_similarity_heatmap(
                    analysis["sim_matrix"],
                    analysis["jd_unique"],
                    analysis["resume_unique"],
                    analysis["evidence_map"]
                )

                # Display dashboard content inside the new tabs
                dashboard.display_dashboard(
                    analysis, radar_fig, heatmap_fig, gaps_df,
                    tab_dash, tab_docs, tab_skills, tab_gap, tab_export
                )

                # Automatically scroll/focus on Dashboard tab after generation
                st.markdown(
                    "<script>window.scrollTo(0,0);</script>", unsafe_allow_html=True
                )

                st.session_state['step_viz_done'] = True
                st.success("🎯 Thank you for using SkillGapAI")

    # ---------- Footer ----------
    st.markdown("""
    <hr>
    <div class='footer'>
         Made by Prerna | SkillGapAI © 2025
    </div>
    """, unsafe_allow_html=True)

if __name__ == "__main__":
    keys_to_init = [
        'resume_raw', 'resume_cleaned', 'resume_skills_data',
        'jd_raw', 'jd_cleaned', 'jd_skills_data',
        'step_extracted', 'step_uploaded_resume', 'step_uploaded_jd'
    ]
    for key in keys_to_init:
        if key not in st.session_state:
            if key.endswith('_data'):
                st.session_state[key] = {}
            elif key.startswith('step_'):
                st.session_state[key] = False
            else:
                st.session_state[key] = None
    main()
