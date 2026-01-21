import streamlit as st
import numpy as np
import pandas as pd
import cv2
from PIL import Image
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import matplotlib.pyplot as plt
import io
import time
import json
from datetime import datetime
import tempfile
import os
from scipy import stats as sp_stats, signal
from skimage import filters, feature, img_as_float
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression

st.set_page_config(
    page_title="Advanced Plant Photosynthetic Efficiency Analyzer",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
    <style>
    .main-header {
        font-size: 2.8rem;
        color: #1a6b3c;
        text-align: center;
        margin-bottom: 0.5rem;
        font-weight: 700;
    }
    .sub-header {
        font-size: 1.4rem;
        color: #2e8b57;
        margin-top: 1rem;
        margin-bottom: 0.5rem;
        font-weight: 600;
        border-bottom: 2px solid #e0e0e0;
        padding-bottom: 0.3rem;
    }
    .metric-card {
        background: linear-gradient(135deg, #f8f9fa 0%, #e9ecef 100%);
        padding: 1.2rem;
        border-radius: 12px;
        border-left: 5px solid #2e8b57;
        box-shadow: 0 4px 6px rgba(0,0,0,0.05);
        margin-bottom: 1rem;
        transition: transform 0.3s ease;
    }
    .metric-card:hover {
        transform: translateY(-5px);
    }
    .warning-card {
        background: linear-gradient(135deg, #fff3cd 0%, #ffeaa7 100%);
        border-left: 5px solid #f39c12;
    }
    .danger-card {
        background: linear-gradient(135deg, #f8d7da 0%, #f5c6cb 100%);
        border-left: 5px solid #dc3545;
    }
    .success-card {
        background: linear-gradient(135deg, #d1ecf1 0%, #bee5eb 100%);
        border-left: 5px solid #17a2b8;
    }
    .info-card {
        background: linear-gradient(135deg, #d1e7ff 0%, #badbff 100%);
        border-left: 5px solid #0d6efd;
    }
    .stButton>button {
        background: linear-gradient(135deg, #2e8b57 0%, #1a6b3c 100%);
        color: white;
        font-weight: 600;
        border: none;
        padding: 0.7rem 1.5rem;
        border-radius: 8px;
        width: 100%;
        transition: all 0.3s ease;
    }
    .stButton>button:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 12px rgba(46, 139, 87, 0.3);
    }
    .tab-container {
        background: white;
        border-radius: 12px;
        padding: 1.5rem;
        box-shadow: 0 4px 12px rgba(0,0,0,0.08);
        margin-top: 1rem;
    }
    .index-card {
        background: linear-gradient(135deg, #f0f7ff 0%, #e6f3ff 100%);
        padding: 1rem;
        border-radius: 10px;
        border: 1px solid #cce5ff;
        margin-bottom: 0.8rem;
    }
    </style>
""", unsafe_allow_html=True)

if 'analysis_results' not in st.session_state:
    st.session_state.analysis_results = None
if 'uploaded_image' not in st.session_state:
    st.session_state.uploaded_image = None
if 'clean_reference' not in st.session_state:
    st.session_state.clean_reference = None
if 'plant_species' not in st.session_state:
    st.session_state.plant_species = "Unknown"
if 'analysis_history' not in st.session_state:
    st.session_state.analysis_history = []
if 'indices_history' not in st.session_state:
    st.session_state.indices_history = []
if 'time_analyzer_data' not in st.session_state:
    st.session_state.time_analyzer_data = {
        'time_points': [],
        'efficiency_data': [],
        'dust_mass_data': [],
        'dai_data': [],
        'csr_data': [],
        'ssi_data': []
    }

class AdvancedSpectralAnalyzer:
    def __init__(self):
        # AS7265x channel mappings (18 channels)
        self.channel_wavelengths = {
            'A': 410, 'B': 435, 'C': 460, 'D': 485, 'E': 510, 'F': 535,
            'G': 560, 'H': 585, 'I': 610, 'J': 645, 'K': 680, 'L': 705,
            'M': 730, 'N': 760, 'O': 810, 'P': 860, 'Q': 900, 'R': 940
        }
        
        # Define band groupings for indices
        self.visible_bands = ['C', 'E', 'G', 'H', 'J', 'K']  # 460, 510, 560, 585, 645, 680 nm
        self.nir_bands = ['O', 'P']  # 810, 860 nm
        self.red_edge_bands = ['L', 'M']  # 705, 730 nm
        self.red_band = 'K'  # 680 nm
        
    def simulate_multispectral_from_rgb(self, rgb_image):
        """Simulate 18-channel spectral data from RGB image"""
        if rgb_image is None or rgb_image.size == 0:
            return {}
            
        # Ensure we have 3-channel RGB
        if len(rgb_image.shape) == 2:  # Grayscale
            rgb_image = cv2.cvtColor(rgb_image, cv2.COLOR_GRAY2RGB)
        elif rgb_image.shape[2] == 4:  # RGBA
            rgb_image = rgb_image[:, :, :3]  # Drop alpha channel
            
        r = rgb_image[:, :, 0].astype(float)
        g = rgb_image[:, :, 1].astype(float)
        b = rgb_image[:, :, 2].astype(float)
        
        # Create simulated spectral bands based on known relationships
        bands = {}
        
        # Visible bands (approximations from RGB)
        bands['C'] = b * 0.8  # 460 nm
        bands['E'] = (g * 0.6 + b * 0.4)  # 510 nm
        bands['G'] = g * 0.9  # 560 nm
        bands['H'] = (g * 0.7 + r * 0.3)  # 585 nm
        bands['J'] = r * 0.8  # 645 nm
        bands['K'] = r * 1.2  # 680 nm (enhanced red absorption)
        
        # Red edge and NIR (simulated)
        bands['L'] = 1.8 * g - 0.5 * r  # 705 nm
        bands['M'] = 2.0 * g - 0.3 * r  # 730 nm
        bands['O'] = 2.5 * g - 0.8 * r - 0.7 * b  # 810 nm
        bands['P'] = 2.3 * g - 0.7 * r - 0.6 * b  # 860 nm
        
        # Clip values
        for key in bands:
            bands[key] = np.clip(bands[key], 0, 255)
        
        return bands
    
    def calculate_dust_attenuation_index(self, bands, clean_bands=None):
        """Calculate DAI (Dust Attenuation Index)"""
        if not bands:
            return {'DAI_absolute': 0, 'NIR_avg': 0, 'Green_avg': 0, 'NIR_Green_ratio': 0}
            
        if clean_bands is None:
            # Single snapshot DAI
            if 'O' not in bands or 'P' not in bands or 'E' not in bands or 'G' not in bands:
                return {'DAI_absolute': 0, 'NIR_avg': 0, 'Green_avg': 0, 'NIR_Green_ratio': 0}
                
            nir_avg = (bands['O'].mean() + bands['P'].mean()) / 2
            green_avg = (bands['E'].mean() + bands['G'].mean()) / 2
            
            if green_avg == 0:
                dai = 0
            else:
                dai = 1 - (nir_avg / green_avg)
            
            return {
                'DAI_absolute': float(dai),
                'NIR_avg': float(nir_avg),
                'Green_avg': float(green_avg),
                'NIR_Green_ratio': float(nir_avg / green_avg) if green_avg != 0 else 0
            }
        else:
            # Delta DAI (clean vs dust)
            if not clean_bands or 'O' not in clean_bands or 'P' not in clean_bands or 'E' not in clean_bands or 'G' not in clean_bands:
                return {'DAI_delta': 0, 'DAI_absolute': 0}
                
            nir_clean = (clean_bands['O'].mean() + clean_bands['P'].mean()) / 2
            green_clean = (clean_bands['E'].mean() + clean_bands['G'].mean()) / 2
            
            nir_dust = (bands['O'].mean() + bands['P'].mean()) / 2
            green_dust = (bands['E'].mean() + bands['G'].mean()) / 2
            
            if nir_clean == 0 or green_clean == 0:
                return {'DAI_delta': 0, 'DAI_absolute': 0}
            
            ratio_clean = nir_clean / green_clean
            ratio_dust = nir_dust / green_dust if green_dust != 0 else 0
            
            dai_delta = (ratio_clean - ratio_dust) / ratio_clean if ratio_clean != 0 else 0
            
            return {
                'DAI_delta': float(dai_delta),
                'DAI_absolute': float(1 - ratio_dust),
                'NIR_clean': float(nir_clean),
                'Green_clean': float(green_clean),
                'NIR_dust': float(nir_dust),
                'Green_dust': float(green_dust),
                'Ratio_clean': float(ratio_clean),
                'Ratio_dust': float(ratio_dust)
            }
    
    def calculate_chlorophyll_stress_ratio(self, bands, clean_bands=None):
        """Calculate CSR (Chlorophyll Stress Ratio)"""
        if not bands or 'L' not in bands or 'M' not in bands or 'K' not in bands:
            return {
                'CSR1_absolute': 0,
                'CSR2_absolute': 0,
                'Red_edge_avg': 0,
                'Red_680': 0,
                'Slope_680_730': 0
            }
        
        # CSR1: Red edge to red ratio
        red_edge_avg = (bands['L'].mean() + bands['M'].mean()) / 2
        red_value = bands['K'].mean()
        
        if red_value == 0:
            csr1 = 0
        else:
            csr1 = red_edge_avg / red_value
        
        # CSR2: Red edge slope
        csr2 = (bands['M'].mean() - bands['K'].mean()) / (730 - 680)  # nm difference
        
        if clean_bands is None:
            return {
                'CSR1_absolute': float(csr1),
                'CSR2_absolute': float(csr2),
                'Red_edge_avg': float(red_edge_avg),
                'Red_680': float(red_value),
                'Slope_680_730': float(csr2 * 50)  # actual slope value
            }
        else:
            # Delta calculations
            if not clean_bands or 'L' not in clean_bands or 'M' not in clean_bands or 'K' not in clean_bands:
                return {
                    'CSR1_delta': 0,
                    'CSR2_delta': 0,
                    'CSR1_absolute': float(csr1),
                    'CSR2_absolute': float(csr2),
                    'CSR1_clean': 0,
                    'CSR2_clean': 0
                }
                
            red_edge_clean = (clean_bands['L'].mean() + clean_bands['M'].mean()) / 2
            red_clean = clean_bands['K'].mean()
            
            csr1_clean = red_edge_clean / red_clean if red_clean != 0 else 0
            csr2_clean = (clean_bands['M'].mean() - clean_bands['K'].mean()) / 50
            
            csr1_delta = csr1 / csr1_clean if csr1_clean != 0 else 0
            csr2_delta = csr2 / csr2_clean if csr2_clean != 0 else 0
            
            return {
                'CSR1_delta': float(csr1_delta),
                'CSR2_delta': float(csr2_delta),
                'CSR1_absolute': float(csr1),
                'CSR2_absolute': float(csr2),
                'CSR1_clean': float(csr1_clean),
                'CSR2_clean': float(csr2_clean)
            }
    
    def calculate_surface_scattering_index(self, bands, image_gray=None):
        """Calculate SSI (Surface Scattering Index)"""
        # Spectral SSI: Visible contrast reduction
        visible_vals = []
        for band in self.visible_bands:
            if band in bands:
                visible_vals.append(bands[band].mean())
        
        if not visible_vals:
            return {
                'SSI_spectral_contrast': 0,
                'SSI_spectral_fit': 0,
                'Visible_mean': 0,
                'Visible_std': 0,
                'Visible_CV': 0
            }
            
        visible_values = np.array(visible_vals)
        v_mean = np.mean(visible_values)
        v_std = np.std(visible_values)
        
        if v_mean == 0:
            ssi_spectral = 0
        else:
            ssi_spectral = 1 - (v_std / v_mean)
        
        # Spectral SSI: Deviation from fitted curve
        wavelengths = [self.channel_wavelengths[band] for band in self.visible_bands if band in bands]
        
        if len(wavelengths) < 3:
            ssi_fit = 0
        else:
            X = np.array(wavelengths).reshape(-1, 1)
            y = np.array([bands[band].mean() for band in self.visible_bands if band in bands])
            
            try:
                poly = PolynomialFeatures(degree=min(2, len(wavelengths)-1))
                X_poly = poly.fit_transform(X)
                model = LinearRegression()
                model.fit(X_poly, y)
                y_pred = model.predict(X_poly)
                residuals = np.abs(y - y_pred)
                ssi_fit = np.mean(residuals) / v_mean if v_mean != 0 else 0
            except:
                ssi_fit = 0
        
        results = {
            'SSI_spectral_contrast': float(ssi_spectral),
            'SSI_spectral_fit': float(ssi_fit),
            'Visible_mean': float(v_mean),
            'Visible_std': float(v_std),
            'Visible_CV': float(v_std / v_mean) if v_mean != 0 else 0
        }
        
        # Image-based SSI if grayscale image provided
        if image_gray is not None and image_gray.size > 0:
            try:
                img_float = img_as_float(image_gray)
                
                # Local variance
                window_size = 7
                kernel = np.ones((window_size, window_size)) / (window_size * window_size)
                local_mean = signal.convolve2d(img_float, kernel, mode='same', boundary='symm')
                local_var = signal.convolve2d(img_float**2, kernel, mode='same', boundary='symm') - local_mean**2
                ssi_img_var = np.mean(local_var)
                
                # Edge density
                edges = filters.sobel(img_float)
                edge_threshold = np.percentile(edges, 90) if edges.size > 0 else 0
                edge_mask = edges > edge_threshold
                ssi_img_edge = np.sum(edge_mask) / edge_mask.size if edge_mask.size > 0 else 0
                
                results.update({
                    'SSI_img_variance': float(ssi_img_var),
                    'SSI_img_edge_density': float(ssi_img_edge),
                    'SSI_combined': float(0.4*ssi_spectral + 0.3*ssi_img_var + 0.3*ssi_img_edge)
                })
            except:
                results.update({
                    'SSI_img_variance': 0,
                    'SSI_img_edge_density': 0,
                    'SSI_combined': float(0.4*ssi_spectral)
                })
        
        return results

class AdvancedImageProcessor:
    def __init__(self):
        self.dust_ranges_hsv = {
            'light': ([0, 0, 180], [180, 40, 230]),
            'medium': ([0, 0, 150], [180, 50, 200]),
            'heavy': ([0, 0, 100], [180, 60, 180])
        }
        
    def process_image(self, image):
        if image is None:
            return None
            
        if isinstance(image, Image.Image):
            image = np.array(image)
        
        # Handle different image formats
        if len(image.shape) == 2:  # Grayscale
            image_rgb = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
        elif len(image.shape) == 3:
            if image.shape[2] == 4:  # RGBA
                # Convert RGBA to RGB
                image_rgb = image[:, :, :3]
            elif image.shape[2] == 3:  # RGB
                # Convert BGR to RGB if needed (OpenCV uses BGR)
                try:
                    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                except:
                    image_rgb = image
            else:
                # Unsupported format, convert to RGB
                image_rgb = cv2.cvtColor(image[:, :, 0], cv2.COLOR_GRAY2RGB)
        else:
            # Unsupported format
            image_rgb = np.zeros((100, 100, 3), dtype=np.uint8)
        
        return image_rgb
    
    def extract_leaf_mask(self, image):
        if image is None:
            return np.array([])
            
        try:
            # Ensure image is in correct format
            if len(image.shape) == 2:  # Grayscale
                hsv_image = cv2.cvtColor(cv2.cvtColor(image, cv2.COLOR_GRAY2RGB), cv2.COLOR_RGB2HSV)
            else:
                hsv_image = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
            
            # Green detection
            lower_green = np.array([35, 40, 40])
            upper_green = np.array([85, 255, 255])
            
            leaf_mask = cv2.inRange(hsv_image, lower_green, upper_green)
            
            # Morphological operations
            kernel = np.ones((5, 5), np.uint8)
            leaf_mask = cv2.morphologyEx(leaf_mask, cv2.MORPH_CLOSE, kernel)
            leaf_mask = cv2.morphologyEx(leaf_mask, cv2.MORPH_OPEN, kernel)
            
            # Remove small objects
            num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(leaf_mask, connectivity=8)
            
            if num_labels > 1:
                sizes = stats[1:, -1]
                max_size = max(sizes) if len(sizes) > 0 else 0
                min_size = max_size * 0.1
                
                leaf_mask_filtered = np.zeros_like(leaf_mask)
                for i in range(1, num_labels):
                    if sizes[i-1] >= min_size:
                        leaf_mask_filtered[labels == i] = 255
                
                leaf_mask = leaf_mask_filtered
        except Exception as e:
            st.warning(f"Error extracting leaf mask: {e}")
            leaf_mask = np.zeros(image.shape[:2], dtype=np.uint8)
        
        return leaf_mask
    
    def detect_dust_with_advanced_metrics(self, image, leaf_mask):
        if image is None or leaf_mask is None or leaf_mask.size == 0:
            return {
                'combined_mask': np.array([]),
                'individual_masks': {},
                'coverage_percentage': 0.0,
                'dust_pixel_count': 0,
                'leaf_pixel_count': 0,
                'intensity_mean': 0.0,
                'intensity_std': 0.0,
                'intensity_skew': 0.0,
                'dust_particle_count': 0,
                'avg_dust_area_pixels': 0.0,
                'dust_density': 0.0
            }
        
        try:
            # Convert to HSV for dust detection
            hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
            
            # Combined dust mask
            combined_mask = np.zeros(image.shape[:2], dtype=np.uint8)
            dust_masks = {}
            
            for range_name, (lower, upper) in self.dust_ranges_hsv.items():
                lower_np = np.array(lower)
                upper_np = np.array(upper)
                mask = cv2.inRange(hsv, lower_np, upper_np)
                dust_masks[range_name] = mask
                combined_mask = cv2.bitwise_or(combined_mask, mask)
            
            # Apply leaf mask
            combined_mask = cv2.bitwise_and(combined_mask, leaf_mask)
            
            # Calculate advanced metrics
            total_pixels = np.sum(leaf_mask > 0)
            dust_pixels = np.sum(combined_mask > 0)
            
            if total_pixels > 0:
                coverage_percentage = (dust_pixels / total_pixels) * 100
            else:
                coverage_percentage = 0
            
            # Dust intensity distribution
            gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
            dust_intensities = gray[combined_mask > 0]
            
            if len(dust_intensities) > 0:
                intensity_mean = np.mean(dust_intensities)
                intensity_std = np.std(dust_intensities)
                intensity_skew = sp_stats.skew(dust_intensities) if len(dust_intensities) > 2 else 0
            else:
                intensity_mean = intensity_std = intensity_skew = 0
            
            # Dust clustering analysis
            num_labels, labels, component_stats, centroids = cv2.connectedComponentsWithStats(combined_mask, connectivity=8)
            
            if num_labels > 1:
                dust_areas = component_stats[1:, -1]
                avg_dust_area = np.mean(dust_areas) if len(dust_areas) > 0 else 0
                dust_count = len(dust_areas)
            else:
                avg_dust_area = 0
                dust_count = 0
            
            return {
                'combined_mask': combined_mask,
                'individual_masks': dust_masks,
                'coverage_percentage': float(coverage_percentage),
                'dust_pixel_count': int(dust_pixels),
                'leaf_pixel_count': int(total_pixels),
                'intensity_mean': float(intensity_mean),
                'intensity_std': float(intensity_std),
                'intensity_skew': float(intensity_skew),
                'dust_particle_count': int(dust_count),
                'avg_dust_area_pixels': float(avg_dust_area),
                'dust_density': float(dust_pixels / total_pixels) if total_pixels > 0 else 0
            }
        except Exception as e:
            st.warning(f"Error in dust detection: {e}")
            return {
                'combined_mask': np.zeros(image.shape[:2], dtype=np.uint8),
                'individual_masks': {},
                'coverage_percentage': 0.0,
                'dust_pixel_count': 0,
                'leaf_pixel_count': 0,
                'intensity_mean': 0.0,
                'intensity_std': 0.0,
                'intensity_skew': 0.0,
                'dust_particle_count': 0,
                'avg_dust_area_pixels': 0.0,
                'dust_density': 0.0
            }
    
    def calculate_texture_features(self, image, mask):
        """Calculate advanced texture features for dust detection"""
        if image is None or mask is None or mask.size == 0 or np.sum(mask > 0) == 0:
            return {}
        
        try:
            gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
            
            # Apply mask
            masked_gray = cv2.bitwise_and(gray, gray, mask=mask)
            
            if np.sum(mask > 0) == 0:
                return {}
            
            # GLCM-like features (simplified)
            from skimage.feature import graycomatrix, graycoprops
            
            try:
                # Rescale to 8 levels for faster computation
                masked_pixels = masked_gray[mask > 0]
                if len(masked_pixels) > 100:
                    rescaled = ((masked_pixels / 255.0 * 7).astype(np.uint8))
                    glcm = graycomatrix(rescaled.reshape(-1, 1), [1], [0], levels=8, symmetric=True)
                    contrast = graycoprops(glcm, 'contrast')[0, 0]
                    dissimilarity = graycoprops(glcm, 'dissimilarity')[0, 0]
                    homogeneity = graycoprops(glcm, 'homogeneity')[0, 0]
                    energy = graycoprops(glcm, 'energy')[0, 0]
                    correlation = graycoprops(glcm, 'correlation')[0, 0]
                else:
                    contrast = dissimilarity = homogeneity = energy = correlation = 0
            except:
                contrast = dissimilarity = homogeneity = energy = correlation = 0
            
            # Local binary patterns
            try:
                from skimage.feature import local_binary_pattern
                radius = 1
                n_points = 8 * radius
                lbp = local_binary_pattern(masked_gray[mask > 0], n_points, radius, method='uniform')
                n_bins = int(lbp.max() + 1)
                if n_bins > 0:
                    lbp_hist, _ = np.histogram(lbp, density=True, bins=n_bins, range=(0, n_bins))
                    lbp_entropy = -np.sum(lbp_hist * np.log2(lbp_hist + 1e-10))
                else:
                    lbp_entropy = 0
            except:
                lbp_entropy = 0
            
            return {
                'texture_contrast': float(contrast),
                'texture_dissimilarity': float(dissimilarity),
                'texture_homogeneity': float(homogeneity),
                'texture_energy': float(energy),
                'texture_correlation': float(correlation),
                'lbp_entropy': float(lbp_entropy)
            }
        except Exception as e:
            st.warning(f"Error calculating texture features: {e}")
            return {}

class PhotosyntheticEfficiencyModel:
    def __init__(self):
        self.species_profiles = {
            "Physocarpus opulifolius": {
                "dust_tolerance": 0.8,
                "recovery_rate": 0.85,
                "sensitivity_factor": 1.0
            },
            "Betula pendula": {
                "dust_tolerance": 0.6,
                "recovery_rate": 0.65,
                "sensitivity_factor": 1.3
            },
            "Quercus cerris": {
                "dust_tolerance": 0.4,
                "recovery_rate": 0.45,
                "sensitivity_factor": 1.5
            },
            "Pinus sylvestris": {
                "dust_tolerance": 0.7,
                "recovery_rate": 0.75,
                "sensitivity_factor": 0.9
            },
            "Platanus x hispanica": {
                "dust_tolerance": 0.9,
                "recovery_rate": 0.90,
                "sensitivity_factor": 0.8
            },
            "Unknown": {
                "dust_tolerance": 0.5,
                "recovery_rate": 0.60,
                "sensitivity_factor": 1.2
            }
        }
    
    def predict_from_indices(self, dai, csr1, csr2, ssi, texture_features, species="Unknown", time_hours=0):
        species_data = self.species_profiles.get(species, self.species_profiles["Unknown"])
        
        # Base efficiency calculation from indices
        base_efficiency = 100
        
        # DAI effect (dust attenuation)
        if isinstance(dai, dict):
            dai_effect = dai.get('DAI_absolute', 0)
        else:
            dai_effect = dai
            
        efficiency_loss_dai = min(dai_effect * 120, 60)  # Max 60% loss from dust attenuation
        
        # CSR effect (chlorophyll stress)
        if isinstance(csr1, dict):
            csr1_val = csr1.get('CSR1_absolute', 1)
        else:
            csr1_val = csr1
            
        csr_effect = max(0.5, min(csr1_val, 2.0))  # Normalize CSR
        efficiency_loss_csr = (1 - csr_effect) * 40  # Max 40% loss from chlorophyll stress
        
        # SSI effect (surface scattering)
        if isinstance(ssi, dict):
            ssi_val = ssi.get('SSI_combined', 0.5)
        else:
            ssi_val = ssi
            
        efficiency_loss_ssi = ssi_val * 30  # Max 30% loss from surface scattering
        
        # Texture effect
        if isinstance(texture_features, dict) and 'texture_contrast' in texture_features:
            texture_effect = texture_features['texture_contrast'] * 20
        else:
            texture_effect = 0
        
        # Combine effects with species sensitivity
        total_loss = (efficiency_loss_dai * 0.4 + 
                     efficiency_loss_csr * 0.3 + 
                     efficiency_loss_ssi * 0.2 + 
                     texture_effect * 0.1) * species_data['sensitivity_factor']
        
        # Time recovery effect
        if time_hours > 0:
            recovery_factor = min(time_hours / 48 * species_data['recovery_rate'], 0.95)
            total_loss *= (1 - recovery_factor)
        
        photosynthetic_efficiency = max(100 - total_loss, 5)
        
        # Determine stress level
        if total_loss < 10:
            stress_level = "Low"
            threshold_status = "Optimal"
        elif total_loss < 25:
            stress_level = "Moderate"
            threshold_status = "Acceptable"
        elif total_loss < 50:
            stress_level = "High"
            threshold_status = "Concerning"
        else:
            stress_level = "Critical"
            threshold_status = "Immediate Action Required"
        
        return {
            'photosynthetic_efficiency': float(photosynthetic_efficiency),
            'efficiency_loss': float(total_loss),
            'stress_level': stress_level,
            'threshold_status': threshold_status,
            'dai_effect': float(efficiency_loss_dai),
            'csr_effect': float(efficiency_loss_csr),
            'ssi_effect': float(efficiency_loss_ssi),
            'texture_effect': float(texture_effect),
            'estimated_recovery_hours': float(48 * (1 - (total_loss / 100))) if time_hours == 0 else 
                                       float(48 * (1 - species_data['recovery_rate']) + time_hours)
        }

class VisualizationSystem:
    def create_spectral_profile_plot(self, bands, clean_bands=None):
        wavelengths = []
        values = []
        labels = []
        
        for band_code, wavelength in [
            ('C', 460), ('E', 510), ('G', 560), ('H', 585),
            ('J', 645), ('K', 680), ('L', 705), ('M', 730),
            ('O', 810), ('P', 860)
        ]:
            if band_code in bands:
                wavelengths.append(wavelength)
                values.append(bands[band_code].mean())
                labels.append(f'{band_code} ({wavelength}nm)')
        
        if not wavelengths:
            fig = go.Figure()
            fig.add_annotation(text="No spectral data available",
                              xref="paper", yref="paper",
                              x=0.5, y=0.5, showarrow=False)
            fig.update_layout(title='Spectral Profile',
                            xaxis_title='Wavelength (nm)',
                            yaxis_title='Reflectance (AU)',
                            height=400,
                            template='plotly_white')
            return fig
        
        fig = go.Figure()
        
        fig.add_trace(go.Scatter(
            x=wavelengths,
            y=values,
            mode='lines+markers',
            name='Current Sample',
            line=dict(color='#2e8b57', width=3),
            marker=dict(size=8)
        ))
        
        if clean_bands is not None:
            clean_values = [clean_bands[band_code].mean() for band_code in 
                          ['C', 'E', 'G', 'H', 'J', 'K', 'L', 'M', 'O', 'P'] 
                          if band_code in clean_bands]
            
            if clean_values:
                fig.add_trace(go.Scatter(
                    x=wavelengths[:len(clean_values)],
                    y=clean_values,
                    mode='lines+markers',
                    name='Clean Reference',
                    line=dict(color='#6c757d', width=2, dash='dash'),
                    marker=dict(size=6)
                ))
        
        fig.update_layout(
            title='Spectral Profile',
            xaxis_title='Wavelength (nm)',
            yaxis_title='Reflectance (AU)',
            height=400,
            template='plotly_white'
        )
        
        return fig
    
    def create_indices_radar_chart(self, indices_dict):
        categories = ['DAI', 'CSR1', 'CSR2', 'SSI Spectral', 'SSI Image', 'Texture']
        
        values = [
            indices_dict.get('DAI_absolute', 0) * 10,  # Scale for visualization
            indices_dict.get('CSR1_absolute', 1),
            indices_dict.get('CSR2_absolute', 0) * 100,
            indices_dict.get('SSI_spectral_contrast', 0) * 10,
            indices_dict.get('SSI_img_variance', 0) * 100 if 'SSI_img_variance' in indices_dict else 0,
            indices_dict.get('texture_contrast', 0) * 10 if 'texture_contrast' in indices_dict else 0
        ]
        
        fig = go.Figure(data=go.Scatterpolar(
            r=values,
            theta=categories,
            fill='toself',
            line_color='#2e8b57',
            fillcolor='rgba(46, 139, 87, 0.3)'
        ))
        
        fig.update_layout(
            polar=dict(
                radialaxis=dict(
                    visible=True,
                    range=[0, max(max(values) * 1.2, 10)]
                )),
            showlegend=False,
            height=400,
            title="Spectral Indices Radar Chart"
        )
        
        return fig
    
    def create_comparison_heatmap(self, clean_results, dusty_results):
        metrics = [
            'Photosynthetic Efficiency',
            'DAI Absolute',
            'CSR1 Absolute',
            'SSI Combined',
            'Dust Coverage %',
            'Texture Contrast'
        ]
        
        clean_values = [
            clean_results.get('efficiency', {}).get('photosynthetic_efficiency', 100),
            clean_results.get('indices', {}).get('DAI_absolute', 0),
            clean_results.get('indices', {}).get('CSR1_absolute', 1),
            clean_results.get('indices', {}).get('SSI_combined', 0) if 'SSI_combined' in clean_results.get('indices', {}) else 0,
            clean_results.get('dust_metrics', {}).get('coverage_percentage', 0),
            clean_results.get('texture_features', {}).get('texture_contrast', 0) if 'texture_features' in clean_results else 0
        ]
        
        dusty_values = [
            dusty_results.get('efficiency', {}).get('photosynthetic_efficiency', 100),
            dusty_results.get('indices', {}).get('DAI_absolute', 0),
            dusty_results.get('indices', {}).get('CSR1_absolute', 1),
            dusty_results.get('indices', {}).get('SSI_combined', 0) if 'SSI_combined' in dusty_results.get('indices', {}) else 0,
            dusty_results.get('dust_metrics', {}).get('coverage_percentage', 0),
            dusty_results.get('texture_features', {}).get('texture_contrast', 0) if 'texture_features' in dusty_results else 0
        ]
        
        # Calculate percentage changes
        changes = []
        for clean, dusty in zip(clean_values, dusty_values):
            if clean != 0:
                change = ((dusty - clean) / clean) * 100
            else:
                change = 0 if dusty == 0 else 100
            changes.append(change)
        
        fig = go.Figure(data=go.Heatmap(
            z=[clean_values, dusty_values, changes],
            y=['Clean', 'Dusty', '% Change'],
            x=metrics,
            colorscale='RdYlGn',
            text=[[f"{v:.1f}" for v in clean_values],
                  [f"{v:.1f}" for v in dusty_values],
                  [f"{v:.1f}%" for v in changes]],
            texttemplate="%{text}",
            textfont={"size": 12}
        ))
        
        fig.update_layout(
            title="Clean vs Dusty Comparison",
            height=300,
            xaxis_title="Metrics",
            yaxis_title="Condition"
        )
        
        return fig

# Initialize systems
spectral_analyzer = AdvancedSpectralAnalyzer()
image_processor = AdvancedImageProcessor()
efficiency_model = PhotosyntheticEfficiencyModel()
visualizer = VisualizationSystem()

st.markdown('<h1 class="main-header">Advanced Multispectral Plant Efficiency Analyzer</h1>', unsafe_allow_html=True)
st.markdown("### Comprehensive Dust Impact Analysis with DAI, CSR, and SSI Indices")

with st.sidebar:
    st.markdown("## Experimental Setup")
    
    plant_species = st.selectbox(
        "Plant Species:",
        ["Unknown", "Physocarpus opulifolius", "Betula pendula", 
         "Quercus cerris", "Pinus sylvestris", "Platanus x hispanica"]
    )
    
    st.session_state.plant_species = plant_species
    
    analysis_mode = st.radio(
        "Analysis Mode:",
        ["Single Image", "Clean vs Dusty Comparison"],
        horizontal=True
    )
    
    time_since_dusting = st.slider(
        "Time since dust deposition (hours):",
        min_value=0,
        max_value=168,
        value=0,
        help="For recovery analysis"
    )
    
    if analysis_mode == "Clean vs Dusty Comparison":
        st.markdown("### Reference Management")
        if st.button("Set Current as Clean Reference"):
            if st.session_state.uploaded_image is not None:
                st.session_state.clean_reference = {
                    'image': st.session_state.uploaded_image,
                    'species': plant_species,
                    'timestamp': datetime.now()
                }
                st.success("Clean reference set!")
    
    if st.button("Run Advanced Analysis", type="primary"):
        st.session_state.run_analysis = True
    
    if st.button("Clear All Data"):
        for key in ['analysis_results', 'uploaded_image', 'clean_reference', 
                   'time_analyzer_data', 'indices_history']:
            if key in st.session_state:
                st.session_state[key] = None
        st.session_state.time_analyzer_data = {
            'time_points': [], 'efficiency_data': [], 'dust_mass_data': [],
            'dai_data': [], 'csr_data': [], 'ssi_data': []
        }
        st.session_state.indices_history = []
        st.rerun()

tab1, tab2, tab3, tab4 = st.tabs(["Image Acquisition", "Spectral Analysis", "Dust Detection", "Time Series"])

with tab1:
    st.markdown("### Image Acquisition System")
    
    col_img1, col_img2 = st.columns(2)
    
    with col_img1:
        input_method = st.radio(
            "Input Method:",
            ["Upload Image", "Live Camera", "Sample Dataset"],
            horizontal=True
        )
        
        if input_method == "Upload Image":
            uploaded_file = st.file_uploader(
                "Upload leaf image (RGB):",
                type=['jpg', 'jpeg', 'png', 'tiff', 'bmp']
            )
            
            if uploaded_file is not None:
                image = Image.open(uploaded_file)
                st.session_state.uploaded_image = image
                
                st.image(image, caption="Uploaded Image", width='stretch')
                
                st.markdown("**Image Metadata:**")
                st.info(f"""
                - Dimensions: {image.size[0]} × {image.size[1]}
                - Mode: {image.mode}
                - Species: {plant_species}
                - Time Point: {time_since_dusting} hours
                """)
        
        elif input_method == "Live Camera":
            camera_image = st.camera_input("Capture leaf image:")
            if camera_image is not None:
                image = Image.open(camera_image)
                st.session_state.uploaded_image = image
        
        else:
            sample_type = st.selectbox(
                "Select sample:",
                ["Clean Leaf", "Light Dust (2h)", "Medium Dust (24h)", "Heavy Dust (48h)"]
            )
            
            # Sample data simulation
            st.info(f"Sample loaded: {sample_type}")
            # In practice, you would load actual sample images
    
    with col_img2:
        if st.session_state.get('clean_reference') is not None:
            st.markdown("### Clean Reference")
            ref = st.session_state.clean_reference
            st.image(ref['image'], caption=f"Clean Reference - {ref['species']}")
            st.caption(f"Set: {ref['timestamp'].strftime('%Y-%m-%d %H:%M')}")
            
            if st.button("Clear Reference"):
                st.session_state.clean_reference = None
                st.rerun()
        else:
            st.markdown("### Reference Status")
            st.warning("No clean reference set")
            st.info("""
            **For best results:**
            1. Capture clean leaf image first
            2. Set as reference using sidebar button
            3. Capture dusty images for comparison
            4. Analyze delta changes (most accurate)
            """)

with tab2:
    st.markdown("### Advanced Spectral Analysis")
    
    if st.session_state.get('run_analysis', False) and st.session_state.uploaded_image is not None:
        with st.spinner("Performing advanced spectral analysis..."):
            try:
                # Process image
                img_array = np.array(st.session_state.uploaded_image)
                processed_img = image_processor.process_image(img_array)
                
                if processed_img is None:
                    st.error("Error processing image. Please try another image.")
                else:
                    # Extract leaf region
                    leaf_mask = image_processor.extract_leaf_mask(processed_img)
                    
                    # Simulate multispectral bands
                    bands = spectral_analyzer.simulate_multispectral_from_rgb(processed_img)
                    
                    # Calculate indices
                    clean_bands = None
                    if st.session_state.clean_reference is not None:
                        clean_img = np.array(st.session_state.clean_reference['image'])
                        clean_processed = image_processor.process_image(clean_img)
                        if clean_processed is not None:
                            clean_bands = spectral_analyzer.simulate_multispectral_from_rgb(clean_processed)
                    
                    # Calculate DAI, CSR, SSI
                    dai_results = spectral_analyzer.calculate_dust_attenuation_index(bands, clean_bands)
                    csr_results = spectral_analyzer.calculate_chlorophyll_stress_ratio(bands, clean_bands)
                    
                    # Convert to grayscale for SSI
                    gray = cv2.cvtColor(processed_img, cv2.COLOR_RGB2GRAY) if processed_img is not None else None
                    ssi_results = spectral_analyzer.calculate_surface_scattering_index(bands, gray)
                    
                    # Detect dust and get texture features
                    dust_results = image_processor.detect_dust_with_advanced_metrics(processed_img, leaf_mask)
                    texture_features = image_processor.calculate_texture_features(processed_img, leaf_mask)
                    
                    # Combine all indices
                    all_indices = {**dai_results, **csr_results, **ssi_results, **texture_features}
                    
                    # Predict efficiency
                    efficiency_results = efficiency_model.predict_from_indices(
                        dai_results, csr_results, csr_results, ssi_results, 
                        texture_features, plant_species, time_since_dusting
                    )
                    
                    # Store results
                    st.session_state.analysis_results = {
                        'efficiency': efficiency_results,
                        'indices': all_indices,
                        'dust_metrics': dust_results,
                        'texture_features': texture_features,
                        'bands': bands,
                        'leaf_mask': leaf_mask,
                        'species': plant_species,
                        'time_point': time_since_dusting
                    }
                    
                    # Add to history
                    st.session_state.indices_history.append({
                        'timestamp': datetime.now(),
                        'indices': all_indices,
                        'efficiency': efficiency_results['photosynthetic_efficiency'],
                        'dust_coverage': dust_results['coverage_percentage']
                    })
                    
                    st.success("Analysis completed successfully!")
            except Exception as e:
                st.error(f"Error during analysis: {str(e)}")
                import traceback
                st.code(traceback.format_exc())
    
    if st.session_state.analysis_results is not None:
        results = st.session_state.analysis_results
        
        st.markdown("#### Core Spectral Indices")
        
        col_idx1, col_idx2, col_idx3, col_idx4 = st.columns(4)
        
        with col_idx1:
            st.markdown('<div class="index-card">', unsafe_allow_html=True)
            st.metric(
                "DAI (Dust Attenuation)",
                f"{results['indices'].get('DAI_absolute', 0):.3f}",
                f"Δ: {results['indices'].get('DAI_delta', 0):.3f}" if 'DAI_delta' in results['indices'] else "Absolute"
            )
            st.caption("Higher = More dust attenuation")
            st.markdown('</div>', unsafe_allow_html=True)
        
        with col_idx2:
            st.markdown('<div class="index-card">', unsafe_allow_html=True)
            st.metric(
                "CSR1 (Chlorophyll Stress)",
                f"{results['indices'].get('CSR1_absolute', 1):.3f}",
                f"Δ: {results['indices'].get('CSR1_delta', 1):.3f}" if 'CSR1_delta' in results['indices'] else "Absolute"
            )
            st.caption("Lower = More chlorophyll stress")
            st.markdown('</div>', unsafe_allow_html=True)
        
        with col_idx3:
            st.markdown('<div class="index-card">', unsafe_allow_html=True)
            st.metric(
                "SSI Combined",
                f"{results['indices'].get('SSI_combined', 0):.3f}",
                "Surface Scattering"
            )
            st.caption("Higher = More surface scattering")
            st.markdown('</div>', unsafe_allow_html=True)
        
        with col_idx4:
            st.markdown('<div class="index-card">', unsafe_allow_html=True)
            st.metric(
                "Texture Contrast",
                f"{results['indices'].get('texture_contrast', 0):.3f}",
                "Dust Texture"
            )
            st.caption("Higher = More dust texture")
            st.markdown('</div>', unsafe_allow_html=True)
        
        st.markdown("---")
        
        col_viz1, col_viz2 = st.columns(2)
        
        with col_viz1:
            # Spectral profile
            clean_bands_for_viz = None
            if st.session_state.clean_reference is not None:
                clean_img = np.array(st.session_state.clean_reference['image'])
                clean_processed = image_processor.process_image(clean_img)
                if clean_processed is not None:
                    clean_bands_for_viz = spectral_analyzer.simulate_multispectral_from_rgb(clean_processed)
            
            st.plotly_chart(
                visualizer.create_spectral_profile_plot(results['bands'], clean_bands_for_viz),
                width='stretch'
            )
        
        with col_viz2:
            # Radar chart
            st.plotly_chart(
                visualizer.create_indices_radar_chart(results['indices']),
                width='stretch'
            )
        
        st.markdown("---")
        
        # Detailed indices table
        st.markdown("#### Detailed Spectral Parameters")
        
        # Group indices
        dai_params = {k: v for k, v in results['indices'].items() if 'DAI' in k or 'NIR' in k or 'Green' in k or 'Ratio' in k}
        csr_params = {k: v for k, v in results['indices'].items() if 'CSR' in k or 'Red' in k or 'Slope' in k}
        ssi_params = {k: v for k, v in results['indices'].items() if 'SSI' in k or 'Visible' in k}
        texture_params = {k: v for k, v in results['indices'].items() if 'texture' in k or 'lbp' in k}
        
        tab_dai, tab_csr, tab_ssi, tab_texture = st.tabs(["DAI Parameters", "CSR Parameters", "SSI Parameters", "Texture Parameters"])
        
        with tab_dai:
            dai_df = pd.DataFrame({
                'Parameter': list(dai_params.keys()),
                'Value': [f"{v:.4f}" for v in dai_params.values()]
            })
            st.dataframe(dai_df, hide_index=True)
        
        with tab_csr:
            csr_df = pd.DataFrame({
                'Parameter': list(csr_params.keys()),
                'Value': [f"{v:.4f}" for v in csr_params.values()]
            })
            st.dataframe(csr_df, hide_index=True)
        
        with tab_ssi:
            ssi_df = pd.DataFrame({
                'Parameter': list(ssi_params.keys()),
                'Value': [f"{v:.4f}" for v in ssi_params.values()]
            })
            st.dataframe(ssi_df, hide_index=True)
        
        with tab_texture:
            texture_df = pd.DataFrame({
                'Parameter': list(texture_params.keys()),
                'Value': [f"{v:.4f}" for v in texture_params.values()]
            })
            st.dataframe(texture_df, hide_index=True)

with tab3:
    st.markdown("### Advanced Dust Detection & Analysis")
    
    if st.session_state.analysis_results is not None:
        results = st.session_state.analysis_results
        dust_metrics = results['dust_metrics']
        
        st.markdown("#### Dust Quantification")
        
        col_dust1, col_dust2, col_dust3, col_dust4 = st.columns(4)
        
        with col_dust1:
            st.metric(
                "Dust Coverage",
                f"{dust_metrics['coverage_percentage']:.1f}%",
                f"{dust_metrics['dust_pixel_count']:,} pixels"
            )
        
        with col_dust2:
            st.metric(
                "Dust Density",
                f"{dust_metrics['dust_density']:.3f}",
                "Pixels/Leaf Area"
            )
        
        with col_dust3:
            st.metric(
                "Dust Particles",
                f"{dust_metrics['dust_particle_count']}",
                f"Avg Area: {dust_metrics['avg_dust_area_pixels']:.1f} px"
            )
        
        with col_dust4:
            st.metric(
                "Intensity Stats",
                f"μ={dust_metrics['intensity_mean']:.1f}",
                f"σ={dust_metrics['intensity_std']:.1f}"
            )
        
        st.markdown("---")
        
        # Visualizations
        col_viz_d1, col_viz_d2 = st.columns(2)
        
        with col_viz_d1:
            # Original and dust mask
            fig, axes = plt.subplots(1, 2, figsize=(12, 4))
            
            # Get processed image from analysis
            if 'processed_img' not in locals():
                img_array = np.array(st.session_state.uploaded_image)
                processed_img = image_processor.process_image(img_array)
            
            axes[0].imshow(processed_img)
            axes[0].set_title("Original Image")
            axes[0].axis('off')
            
            # Check if dust mask exists and has data
            if 'combined_mask' in dust_metrics and dust_metrics['combined_mask'].size > 0 and np.any(dust_metrics['combined_mask'] > 0):
                axes[1].imshow(dust_metrics['combined_mask'], cmap='gray')
                axes[1].set_title(f"Dust Detection: {dust_metrics['coverage_percentage']:.1f}% coverage")
            else:
                axes[1].text(0.5, 0.5, "No dust detected", 
                           horizontalalignment='center',
                           verticalalignment='center',
                           transform=axes[1].transAxes)
                axes[1].set_title("Dust Detection")
            
            axes[1].axis('off')
            
            st.pyplot(fig)
        
        with col_viz_d2:
            # Leaf mask and overlay
            fig, axes = plt.subplots(1, 2, figsize=(12, 4))
            
            if 'leaf_mask' in results and results['leaf_mask'].size > 0 and np.any(results['leaf_mask'] > 0):
                axes[0].imshow(results['leaf_mask'], cmap='gray')
                axes[0].set_title(f"Leaf Area: {dust_metrics['leaf_pixel_count']:,} pixels")
            else:
                axes[0].text(0.5, 0.5, "No leaf area detected", 
                           horizontalalignment='center',
                           verticalalignment='center',
                           transform=axes[0].transAxes)
                axes[0].set_title("Leaf Area")
            axes[0].axis('off')
            
            # Create overlay - FIXED FOR ALL IMAGE FORMATS
            overlay = processed_img.copy()
            
            # Ensure overlay is always 3-channel RGB
            if len(overlay.shape) == 2:  # Grayscale
                overlay = cv2.cvtColor(overlay, cv2.COLOR_GRAY2RGB)
            elif overlay.shape[2] == 4:  # RGBA
                overlay = overlay[:, :, :3]  # Drop alpha channel
            elif overlay.shape[2] == 1:  # Single channel
                overlay = cv2.cvtColor(overlay, cv2.COLOR_GRAY2RGB)
            
            dust_mask = dust_metrics.get('combined_mask', np.zeros(processed_img.shape[:2], dtype=np.uint8))
            
            # Check if there are any dust pixels
            if dust_mask.size > 0 and np.any(dust_mask > 0):
                # Create red overlay for dust pixels
                overlay[dust_mask > 0] = [255, 0, 0]
                title_suffix = " - Dust detected (Red)"
            else:
                title_suffix = " - No dust detected"
            
            axes[1].imshow(overlay)
            axes[1].set_title(f"Dust Overlay{title_suffix}")
            axes[1].axis('off')
            
            st.pyplot(fig)
        
        st.markdown("---")
        
        # Efficiency prediction
        st.markdown("#### Photosynthetic Efficiency Prediction")
        
        col_eff1, col_eff2, col_eff3 = st.columns(3)
        
        with col_eff1:
            st.metric(
                "Predicted Efficiency",
                f"{results['efficiency']['photosynthetic_efficiency']:.1f}%",
                f"Loss: {results['efficiency']['efficiency_loss']:.1f}%"
            )
        
        with col_eff2:
            st.metric(
                "Stress Level",
                results['efficiency']['stress_level'],
                results['efficiency']['threshold_status']
            )
        
        with col_eff3:
            st.metric(
                "Estimated Recovery",
                f"{results['efficiency']['estimated_recovery_hours']:.1f} h",
                f"Species: {plant_species}"
            )
        
        # Contribution breakdown
        st.markdown("##### Loss Contribution Breakdown")
        
        loss_data = {
            'Factor': ['DAI (Dust Attenuation)', 'CSR (Chlorophyll Stress)', 
                      'SSI (Surface Scattering)', 'Texture Effects'],
            'Contribution %': [
                results['efficiency']['dai_effect'],
                results['efficiency']['csr_effect'],
                results['efficiency']['ssi_effect'],
                results['efficiency']['texture_effect']
            ],
            'Weight': [0.4, 0.3, 0.2, 0.1]
        }
        
        loss_df = pd.DataFrame(loss_data)
        loss_df['Weighted Loss'] = loss_df['Contribution %'] * loss_df['Weight']
        
        fig = px.bar(loss_df, x='Factor', y='Weighted Loss',
                    title='Contributions to Photosynthetic Loss',
                    color='Factor', color_discrete_sequence=px.colors.qualitative.Set3)
        st.plotly_chart(fig, width='stretch')
        
        # Comparison if clean reference exists
        if st.session_state.clean_reference is not None and analysis_mode == "Clean vs Dusty Comparison":
            st.markdown("---")
            st.markdown("#### Clean vs Dusty Comparison")
            
            try:
                # Need to analyze clean reference
                clean_img = np.array(st.session_state.clean_reference['image'])
                clean_processed = image_processor.process_image(clean_img)
                if clean_processed is not None:
                    clean_leaf_mask = image_processor.extract_leaf_mask(clean_processed)
                    clean_bands = spectral_analyzer.simulate_multispectral_from_rgb(clean_processed)
                    clean_dust_results = image_processor.detect_dust_with_advanced_metrics(clean_processed, clean_leaf_mask)
                    clean_gray = cv2.cvtColor(clean_processed, cv2.COLOR_RGB2GRAY)
                    clean_ssi = spectral_analyzer.calculate_surface_scattering_index(clean_bands, clean_gray)
                    clean_texture = image_processor.calculate_texture_features(clean_processed, clean_leaf_mask)
                    
                    clean_results = {
                        'efficiency': {'photosynthetic_efficiency': 100},
                        'indices': {**spectral_analyzer.calculate_dust_attenuation_index(clean_bands),
                                   **spectral_analyzer.calculate_chlorophyll_stress_ratio(clean_bands),
                                   **clean_ssi, **clean_texture},
                        'dust_metrics': clean_dust_results,
                        'texture_features': clean_texture
                    }
                    
                    st.plotly_chart(
                        visualizer.create_comparison_heatmap(clean_results, results),
                        width='stretch'
                    )
            except Exception as e:
                st.warning(f"Could not create comparison: {str(e)}")

with tab4:
    st.markdown("### Time Series & Historical Analysis")
    
    if len(st.session_state.indices_history) > 0:
        # Prepare time series data
        times = [h['timestamp'] for h in st.session_state.indices_history]
        efficiencies = [h['efficiency'] for h in st.session_state.indices_history]
        dust_coverages = [h['dust_coverage'] for h in st.session_state.indices_history]
        
        # Extract key indices over time
        dai_history = [h['indices'].get('DAI_absolute', 0) for h in st.session_state.indices_history]
        csr_history = [h['indices'].get('CSR1_absolute', 1) for h in st.session_state.indices_history]
        ssi_history = [h['indices'].get('SSI_combined', 0) for h in st.session_state.indices_history]
        
        # Create time series plot
        fig = make_subplots(rows=2, cols=1, subplot_titles=("Efficiency & Dust Coverage", "Spectral Indices"))
        
        # Efficiency and dust
        fig.add_trace(
            go.Scatter(x=times, y=efficiencies, name="Efficiency", 
                      line=dict(color='#2e8b57', width=3)),
            row=1, col=1
        )
        
        fig.add_trace(
            go.Scatter(x=times, y=dust_coverages, name="Dust Coverage", 
                      line=dict(color='#dc3545', width=3, dash='dash'), yaxis='y2'),
            row=1, col=1
        )
        
        # Spectral indices
        fig.add_trace(
            go.Scatter(x=times, y=dai_history, name="DAI", 
                      line=dict(color='#ff6b6b', width=2)),
            row=2, col=1
        )
        
        fig.add_trace(
            go.Scatter(x=times, y=csr_history, name="CSR1", 
                      line=dict(color='#4ecdc4', width=2)),
            row=2, col=1
        )
        
        fig.add_trace(
            go.Scatter(x=times, y=ssi_history, name="SSI", 
                      line=dict(color='#45b7d1', width=2)),
            row=2, col=1
        )
        
        fig.update_layout(height=600, showlegend=True)
        fig.update_yaxes(title_text="Efficiency (%)", row=1, col=1)
        fig.update_yaxes(title_text="Dust Coverage (%)", row=1, col=1, secondary_y=True)
        fig.update_yaxes(title_text="Index Value", row=2, col=1)
        
        st.plotly_chart(fig, width='stretch')
        
        # Statistical analysis
        st.markdown("#### Statistical Analysis")
        
        if len(st.session_state.indices_history) >= 3:
            col_stat1, col_stat2, col_stat3 = st.columns(3)
            
            with col_stat1:
                eff_trend = "Improving" if efficiencies[-1] > efficiencies[0] else "Declining"
                st.metric(
                    "Efficiency Trend",
                    f"{eff_trend}",
                    f"{efficiencies[-1] - efficiencies[0]:+.1f}% change"
                )
            
            with col_stat2:
                dai_change = ((dai_history[-1] - dai_history[0]) / dai_history[0] * 100) if dai_history[0] != 0 else 0
                st.metric(
                    "DAI Change",
                    f"{dai_change:.1f}%",
                    "Dust Attenuation"
                )
            
            with col_stat3:
                avg_recovery_rate = (efficiencies[-1] - efficiencies[0]) / len(times) if len(times) > 1 else 0
                st.metric(
                    "Avg Recovery Rate",
                    f"{avg_recovery_rate:.2f}%/sample",
                    f"{len(times)} samples"
                )
        
        # Export data
        st.markdown("#### Export Analysis Data")
        
        if st.button("Export All Data to CSV"):
            export_data = []
            for i, hist in enumerate(st.session_state.indices_history):
                row = {
                    'timestamp': hist['timestamp'].isoformat(),
                    'efficiency': hist['efficiency'],
                    'dust_coverage': hist['dust_coverage'],
                    'species': plant_species
                }
                # Add all indices
                for key, value in hist['indices'].items():
                    row[key] = value
                export_data.append(row)
            
            df_export = pd.DataFrame(export_data)
            csv = df_export.to_csv(index=False)
            
            st.download_button(
                label="Download CSV",
                data=csv,
                file_name=f"spectral_analysis_{plant_species}_{datetime.now().strftime('%Y%m%d_%H%M')}.csv",
                mime="text/csv"
            )
    
    else:
        st.info("""
        **Time Series Analysis**
        
        Collect data over time to analyze:
        - Recovery patterns after dust deposition
        - Degradation rates
        - Species-specific resilience
        - Index correlations with efficiency
        
        **Experimental Protocol:**
        1. Capture clean reference image
        2. Apply dust and capture at intervals (0h, 2h, 24h, 48h)
        3. Monitor recovery under controlled conditions
        4. Analyze patterns using advanced indices
        """)

st.markdown("---")
st.markdown(
    """
    <div style='text-align: center; color: #6c757d; font-size: 0.9rem; padding: 1rem;'>
    <strong>Advanced Multispectral Photosynthetic Efficiency Analyzer</strong> | 
    DAI • CSR • SSI Indices | 
    Quantitative Dust Impact Assessment | 
    Version 3.0
    </div>
    """,
    unsafe_allow_html=True
)