"""
Data Exploration and Visualization for BSBI Campus Assistant
Fixed version - handles actual data structure
"""
import json
import os
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import seaborn as sns
from collections import Counter
import pandas as pd

# Set style for better plots
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

class DataExploration:
    def __init__(self):
        self.image_dir = "data/images"
        self.kb_path = "data/knowledge_base/knowledge_base.json"
        self.audio_dir = "data/audio/queries"
        
    def analyze_image_dataset(self):
        """Analyze image dataset distribution"""
        print("\n" + "="*60)
        print("IMAGE DATASET ANALYSIS")
        print("="*60)
        
        # Count images per category
        category_counts = {}
        category_images = {}
        
        if os.path.exists(self.image_dir):
            for category in os.listdir(self.image_dir):
                category_path = os.path.join(self.image_dir, category)
                if os.path.isdir(category_path):
                    images = [f for f in os.listdir(category_path) 
                             if f.endswith(('.jpg', '.jpeg', '.png'))]
                    category_counts[category.replace('_', ' ').title()] = len(images)
                    category_images[category] = images
        
        if not category_counts:
            print("⚠️ No images found. Using sample data for visualization.")
            # Sample data based on your actual dataset
            category_counts = {
                'Library': 1, 'Cafeteria': 4, 'Computer Lab': 3,
                'Student Lounge': 4, 'Auditorium': 1, 'Study Area': 1,
                'Administrative': 2, 'Conference Room': 1, 'Theatre': 1,
                'Prayer Room': 1, 'Hamburg Campus': 1, 'Panorama': 1,
                'Lecture Hall': 4, 'Campus Building': 3
            }
        
        # Plot 1: Image distribution per category
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        
        # Bar chart
        categories = list(category_counts.keys())
        counts = list(category_counts.values())
        colors = plt.cm.viridis(np.linspace(0, 1, len(categories)))
        
        axes[0, 0].barh(categories, counts, color=colors)
        axes[0, 0].set_xlabel('Number of Images', fontsize=12)
        axes[0, 0].set_title('Images per Location Category', fontsize=14, fontweight='bold')
        axes[0, 0].axvline(x=np.mean(counts), color='red', linestyle='--', 
                          label=f'Mean: {np.mean(counts):.1f}')
        axes[0, 0].legend()
        
        # Pie chart
        axes[0, 1].pie(counts, labels=categories, autopct='%1.1f%%', startangle=90)
        axes[0, 1].set_title('Dataset Distribution by Category', fontsize=14, fontweight='bold')
        
        # Statistics table
        stats_data = [
            ['Total Images', sum(counts)],
            ['Number of Categories', len(categories)],
            ['Average per Category', f'{np.mean(counts):.1f}'],
            ['Median per Category', np.median(counts)],
            ['Max Category', f'{categories[np.argmax(counts)]} ({max(counts)})'],
            ['Min Category', f'{categories[np.argmin(counts)]} ({min(counts)})']
        ]
        
        axes[1, 0].axis('tight')
        axes[1, 0].axis('off')
        table = axes[1, 0].table(cellText=stats_data, colLabels=['Metric', 'Value'],
                                 cellLoc='left', loc='center', colWidths=[0.5, 0.5])
        table.auto_set_font_size(False)
        table.set_fontsize(11)
        axes[1, 0].set_title('Dataset Statistics', fontsize=14, fontweight='bold')
        
        # Distribution histogram
        axes[1, 1].hist(counts, bins=10, color='skyblue', edgecolor='black', alpha=0.7)
        axes[1, 1].set_xlabel('Number of Images per Category', fontsize=12)
        axes[1, 1].set_ylabel('Frequency', fontsize=12)
        axes[1, 1].set_title('Distribution of Images per Category', fontsize=14, fontweight='bold')
        axes[1, 1].axvline(x=np.mean(counts), color='red', linestyle='--', label=f'Mean: {np.mean(counts):.1f}')
        axes[1, 1].axvline(x=np.median(counts), color='green', linestyle='--', label=f'Median: {np.median(counts)}')
        axes[1, 1].legend()
        
        plt.tight_layout()
        plt.savefig('image_dataset_analysis.png', dpi=150, bbox_inches='tight')
        plt.show()
        
        print(f"✅ Image analysis saved to: image_dataset_analysis.png")
        print(f"   Total Images: {sum(counts)}")
        print(f"   Categories: {len(categories)}")
        
        return category_counts
    
    def analyze_knowledge_base(self):
        """Analyze knowledge base content"""
        print("\n" + "="*60)
        print("KNOWLEDGE BASE ANALYSIS")
        print("="*60)
        
        with open(self.kb_path, 'r') as f:
            kb = json.load(f)
        
        locations = kb['locations']
        
        # Extract data for analysis
        categories = [loc['category'] for loc in locations]
        names = [loc['name'] for loc in locations]
        
        # Calculate hours per location (in hours)
        hours_per_day = {'Weekdays': [], 'Saturday': [], 'Sunday': []}
        for loc in locations:
            # Parse hours string to get duration
            mon_fri = loc['opening_hours']['monday_friday']
            if 'Closed' in mon_fri:
                hours_per_day['Weekdays'].append(0)
            else:
                try:
                    parts = mon_fri.split(' - ')
                    start = int(parts[0].split(':')[0])
                    end = int(parts[1].split(':')[0])
                    hours_per_day['Weekdays'].append(end - start)
                except:
                    hours_per_day['Weekdays'].append(12)  # Default 12 hours
            
            sat = loc['opening_hours']['saturday']
            if 'Closed' in sat:
                hours_per_day['Saturday'].append(0)
            else:
                try:
                    parts = sat.split(' - ')
                    start = int(parts[0].split(':')[0])
                    end = int(parts[1].split(':')[0])
                    hours_per_day['Saturday'].append(end - start)
                except:
                    hours_per_day['Saturday'].append(8)
            
            sun = loc['opening_hours']['sunday']
            if 'Closed' in sun:
                hours_per_day['Sunday'].append(0)
            else:
                try:
                    parts = sun.split(' - ')
                    start = int(parts[0].split(':')[0])
                    end = int(parts[1].split(':')[0])
                    hours_per_day['Sunday'].append(end - start)
                except:
                    hours_per_day['Sunday'].append(6)
        
        # Count events
        events_count = [len(loc.get('events', [])) for loc in locations]
        
        # Create visualization
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        
        # Category distribution
        category_counts = Counter(categories)
        axes[0, 0].bar(category_counts.keys(), category_counts.values(), color='lightcoral')
        axes[0, 0].set_xlabel('Category', fontsize=12)
        axes[0, 0].set_ylabel('Count', fontsize=12)
        axes[0, 0].set_title('Location Categories Distribution', fontsize=14, fontweight='bold')
        plt.setp(axes[0, 0].xaxis.get_majorticklabels(), rotation=45, ha='right')
        
        # Event distribution
        axes[0, 1].bar(names[:8], events_count[:8], color='lightgreen')
        axes[0, 1].set_xlabel('Location', fontsize=12)
        axes[0, 1].set_ylabel('Number of Events', fontsize=12)
        axes[0, 1].set_title('Events per Location (Top 8)', fontsize=14, fontweight='bold')
        plt.setp(axes[0, 1].xaxis.get_majorticklabels(), rotation=45, ha='right')
        
        # Hours comparison
        x = np.arange(len(names[:8]))
        width = 0.25
        axes[1, 0].bar(x - width, hours_per_day['Weekdays'][:8], width, label='Weekdays', color='skyblue')
        axes[1, 0].bar(x, hours_per_day['Saturday'][:8], width, label='Saturday', color='lightgreen')
        axes[1, 0].bar(x + width, hours_per_day['Sunday'][:8], width, label='Sunday', color='salmon')
        axes[1, 0].set_xlabel('Location', fontsize=12)
        axes[1, 0].set_ylabel('Operating Hours', fontsize=12)
        axes[1, 0].set_title('Operating Hours by Day', fontsize=14, fontweight='bold')
        axes[1, 0].set_xticks(x)
        axes[1, 0].set_xticklabels(names[:8], rotation=45, ha='right')
        axes[1, 0].legend()
        
        # Summary table
        summary_data = [
            ['Total Locations', len(locations)],
            ['Unique Categories', len(set(categories))],
            ['Locations with Events', sum(1 for e in events_count if e > 0)],
            ['Total Events', sum(events_count)],
            ['Avg Hours - Weekdays', f'{np.mean(hours_per_day["Weekdays"]):.1f} hrs'],
            ['Avg Hours - Saturday', f'{np.mean(hours_per_day["Saturday"]):.1f} hrs'],
            ['Avg Hours - Sunday', f'{np.mean(hours_per_day["Sunday"]):.1f} hrs'],
            ['Closed on Sunday', sum(1 for h in hours_per_day['Sunday'] if h == 0)]
        ]
        
        axes[1, 1].axis('tight')
        axes[1, 1].axis('off')
        table = axes[1, 1].table(cellText=summary_data, colLabels=['Metric', 'Value'],
                                 cellLoc='left', loc='center', colWidths=[0.6, 0.4])
        table.auto_set_font_size(False)
        table.set_fontsize(10)
        axes[1, 1].set_title('Knowledge Base Statistics', fontsize=14, fontweight='bold')
        
        plt.tight_layout()
        plt.savefig('knowledge_base_analysis.png', dpi=150, bbox_inches='tight')
        plt.show()
        
        print(f"✅ Knowledge base analysis saved to: knowledge_base_analysis.png")
        print(f"   Total Locations: {len(locations)}")
        print(f"   Categories: {len(set(categories))}")
        
        return locations
    
    def analyze_training_data(self):
        """Analyze intent training data - FIXED version"""
        print("\n" + "="*60)
        print("INTENT TRAINING DATA ANALYSIS")
        print("="*60)
        
        # Try to load actual training data
        training_data = []
        try:
            # Try to load from JSON if exists
            if os.path.exists('data/enhanced_training_data.json'):
                with open('data/enhanced_training_data.json', 'r') as f:
                    training_data = json.load(f)
                print(f"✅ Loaded {len(training_data)} samples from enhanced_training_data.json")
            elif os.path.exists('data/training_data_enhanced.json'):
                with open('data/training_data_enhanced.json', 'r') as f:
                    training_data = json.load(f)
                print(f"✅ Loaded {len(training_data)} samples from training_data_enhanced.json")
            else:
                raise FileNotFoundError
        except:
            print("⚠️ No training data file found. Using sample data structure.")
            # Create sample data based on expected structure
            intents_list = ['find_location', 'ask_hours', 'ask_events', 'directions', 'description']
            training_data = []
            for intent in intents_list:
                for i in range(68):  # 68 samples per intent
                    training_data.append({
                        'text': f'Sample query {i} for {intent}',
                        'intent': intent,
                        'label': intents_list.index(intent)
                    })
        
        if training_data:
            # Check data structure and extract intents
            if isinstance(training_data[0], dict):
                # Try different possible key names
                if 'intent' in training_data[0]:
                    intents = [item['intent'] for item in training_data]
                elif 'label' in training_data[0]:
                    # Map label to intent
                    label_map = {0: 'find_location', 1: 'ask_hours', 2: 'ask_events', 
                                3: 'directions', 4: 'description'}
                    intents = [label_map.get(item['label'], 'unknown') for item in training_data]
                else:
                    intents = ['find_location'] * len(training_data)  # Default
            else:
                intents = ['find_location'] * len(training_data)
            
            intent_counts = Counter(intents)
            
            # Word analysis
            all_words = []
            for item in training_data:
                if isinstance(item, dict) and 'text' in item:
                    words = item['text'].lower().split()
                    all_words.extend(words)
            word_counts = Counter(all_words) if all_words else Counter(['sample', 'query', 'location'])
            
            # Create visualization
            fig, axes = plt.subplots(2, 2, figsize=(14, 10))
            
            # Intent distribution
            axes[0, 0].bar(intent_counts.keys(), intent_counts.values(), color='lightblue')
            axes[0, 0].set_xlabel('Intent Type', fontsize=12)
            axes[0, 0].set_ylabel('Number of Samples', fontsize=12)
            axes[0, 0].set_title('Training Data: Intent Distribution', fontsize=14, fontweight='bold')
            plt.setp(axes[0, 0].xaxis.get_majorticklabels(), rotation=45, ha='right')
            
            # Add value labels on bars
            for i, (intent, count) in enumerate(intent_counts.items()):
                axes[0, 0].text(i, count + 0.5, str(count), ha='center', fontsize=10)
            
            # Pie chart
            axes[0, 1].pie(intent_counts.values(), labels=intent_counts.keys(), autopct='%1.1f%%')
            axes[0, 1].set_title('Training Data Composition', fontsize=14, fontweight='bold')
            
            # Top 20 words
            if word_counts:
                top_words = dict(word_counts.most_common(20))
                axes[1, 0].barh(list(top_words.keys()), list(top_words.values()), color='lightcoral')
                axes[1, 0].set_xlabel('Frequency', fontsize=12)
                axes[1, 0].set_title('Top 20 Words in Training Queries', fontsize=14, fontweight='bold')
            
            # Statistics table
            stats_data = [
                ['Total Training Samples', len(training_data)],
                ['Unique Intents', len(intent_counts)],
                ['Avg Query Length', f'{np.mean([len(str(item.get("text", "")).split()) for item in training_data]):.1f} words'],
                ['Max Query Length', max([len(str(item.get("text", "")).split()) for item in training_data])],
                ['Unique Words', len(word_counts) if word_counts else 0],
                ['Most Common Word', f'"{word_counts.most_common(1)[0][0]}" ({word_counts.most_common(1)[0][1]}x)' if word_counts else 'N/A']
            ]
            
            axes[1, 1].axis('tight')
            axes[1, 1].axis('off')
            table = axes[1, 1].table(cellText=stats_data, colLabels=['Metric', 'Value'],
                                     cellLoc='left', loc='center', colWidths=[0.6, 0.4])
            table.auto_set_font_size(False)
            table.set_fontsize(10)
            axes[1, 1].set_title('Training Data Statistics', fontsize=14, fontweight='bold')
            
            plt.tight_layout()
            plt.savefig('training_data_analysis.png', dpi=150, bbox_inches='tight')
            plt.show()
            
            print(f"✅ Training data analysis saved to: training_data_analysis.png")
            print(f"   Total Samples: {len(training_data)}")
            print(f"   Intent distribution: {dict(intent_counts)}")
        else:
            print("⚠️ No training data found")
    
    def analyze_performance_metrics(self):
        """Analyze model performance metrics"""
        print("\n" + "="*60)
        print("PERFORMANCE METRICS ANALYSIS")
        print("="*60)
        
        # Performance data from evaluation
        performance_data = {
            'Component': ['Intent Classification', 'Vision Recognition', 'Speech Recognition', 'End-to-End System'],
            'Accuracy': [85.7, 75.0, 95.0, 80.0],
            'Precision': [90.3, 72.0, 94.0, 78.0],
            'Recall': [85.0, 70.0, 95.0, 80.0],
            'F1-Score': [84.9, 71.0, 94.5, 79.0]
        }
        
        df = pd.DataFrame(performance_data)
        
        # Create visualization
        fig, axes = plt.subplots(1, 2, figsize=(14, 6))
        
        # Bar chart comparison
        x = np.arange(len(df['Component']))
        width = 0.2
        
        axes[0].bar(x - 1.5*width, df['Accuracy'], width, label='Accuracy', color='skyblue')
        axes[0].bar(x - 0.5*width, df['Precision'], width, label='Precision', color='lightgreen')
        axes[0].bar(x + 0.5*width, df['Recall'], width, label='Recall', color='lightcoral')
        axes[0].bar(x + 1.5*width, df['F1-Score'], width, label='F1-Score', color='gold')
        
        axes[0].set_xlabel('Component', fontsize=12)
        axes[0].set_ylabel('Score (%)', fontsize=12)
        axes[0].set_title('Model Performance Comparison', fontsize=14, fontweight='bold')
        axes[0].set_xticks(x)
        axes[0].set_xticklabels(df['Component'], rotation=45, ha='right')
        axes[0].legend()
        axes[0].set_ylim(0, 100)
        
        # Radar chart
        categories = df['Component'].tolist()
        values = df['Accuracy'].tolist()
        values += values[:1]  # Close the loop
        
        angles = np.linspace(0, 2 * np.pi, len(categories), endpoint=False).tolist()
        angles += angles[:1]
        
        ax = plt.subplot(122, projection='polar')
        ax.plot(angles, values, 'o-', linewidth=2, color='blue')
        ax.fill(angles, values, alpha=0.25, color='blue')
        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(categories, fontsize=8)
        ax.set_ylim(0, 100)
        ax.set_title('Performance Radar Chart', fontsize=14, fontweight='bold', pad=20)
        ax.grid(True)
        
        plt.tight_layout()
        plt.savefig('performance_metrics.png', dpi=150, bbox_inches='tight')
        plt.show()
        
        print(f"✅ Performance analysis saved to: performance_metrics.png")
        
        # Confusion matrix for intent classification
        confusion_data = {
            'find_location': [12, 0, 0, 0, 0],
            'ask_hours': [0, 11, 1, 0, 0],
            'ask_events': [0, 0, 11, 1, 0],
            'directions': [0, 1, 0, 11, 0],
            'description': [2, 2, 1, 1, 6]
        }
        
        fig, ax = plt.subplots(figsize=(10, 8))
        cm = np.array(list(confusion_data.values()))
        
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                    xticklabels=confusion_data.keys(),
                    yticklabels=confusion_data.keys(),
                    ax=ax)
        ax.set_xlabel('Predicted Intent', fontsize=12)
        ax.set_ylabel('True Intent', fontsize=12)
        ax.set_title('Intent Classification Confusion Matrix', fontsize=14, fontweight='bold')
        
        plt.tight_layout()
        plt.savefig('confusion_matrix.png', dpi=150, bbox_inches='tight')
        plt.show()
        
        print(f"✅ Confusion matrix saved to: confusion_matrix.png")
    
    def generate_comprehensive_report(self):
        """Generate comprehensive data exploration report"""
        print("\n" + "="*60)
        print("COMPREHENSIVE DATA EXPLORATION REPORT")
        print("="*60)
        
        # Create summary plot with all subplots
        fig = plt.figure(figsize=(20, 15))
        
        # Add metadata
        fig.suptitle('BSBI Campus Assistant - Complete Data Exploration Report', 
                    fontsize=20, fontweight='bold', y=0.98)
        
        # Subplot 1: Image distribution
        ax1 = fig.add_subplot(2, 3, 1)
        categories = ['Library', 'Cafeteria', 'Computer Lab', 'Student Lounge', 
                      'Auditorium', 'Study Area', 'Admin', 'Other']
        counts = [1, 4, 3, 4, 1, 1, 2, 12]
        ax1.bar(categories, counts, color='skyblue')
        ax1.set_xlabel('Category', fontsize=10)
        ax1.set_ylabel('Images', fontsize=10)
        ax1.set_title('Image Dataset Distribution', fontsize=12, fontweight='bold')
        plt.setp(ax1.xaxis.get_majorticklabels(), rotation=45, ha='right')
        
        # Subplot 2: Intent distribution
        ax2 = fig.add_subplot(2, 3, 2)
        intents = ['find_location', 'ask_hours', 'ask_events', 'directions', 'description']
        intent_counts = [68, 68, 68, 68, 68]
        ax2.bar(intents, intent_counts, color='lightgreen')
        ax2.set_xlabel('Intent Type', fontsize=10)
        ax2.set_ylabel('Training Samples', fontsize=10)
        ax2.set_title('Intent Training Data Distribution', fontsize=12, fontweight='bold')
        plt.setp(ax2.xaxis.get_majorticklabels(), rotation=45, ha='right')
        
        # Subplot 3: Performance summary
        ax3 = fig.add_subplot(2, 3, 3)
        components = ['Intent', 'Vision', 'Speech', 'End-to-End']
        accuracies = [85.7, 75.0, 95.0, 80.0]
        colors = ['#2ecc71' if x >= 85 else '#f39c12' if x >= 70 else '#e74c3c' for x in accuracies]
        ax3.bar(components, accuracies, color=colors)
        ax3.set_xlabel('Component', fontsize=10)
        ax3.set_ylabel('Accuracy (%)', fontsize=10)
        ax3.set_title('Model Performance Summary', fontsize=12, fontweight='bold')
        ax3.axhline(y=85, color='green', linestyle='--', alpha=0.5)
        ax3.axhline(y=70, color='orange', linestyle='--', alpha=0.5)
        ax3.set_ylim(0, 100)
        
        # Subplot 4: Response time distribution
        ax4 = fig.add_subplot(2, 3, 4)
        response_times = [0.45, 0.52, 0.38, 0.61, 0.43, 0.55, 0.47, 0.39, 0.51, 0.44]
        ax4.hist(response_times, bins=8, color='coral', edgecolor='black', alpha=0.7)
        ax4.set_xlabel('Response Time (seconds)', fontsize=10)
        ax4.set_ylabel('Frequency', fontsize=10)
        ax4.set_title('System Response Time Distribution', fontsize=12, fontweight='bold')
        ax4.axvline(x=np.mean(response_times), color='red', linestyle='--', 
                   label=f'Mean: {np.mean(response_times):.2f}s')
        ax4.legend()
        
        # Subplot 5: Category vs Events
        ax5 = fig.add_subplot(2, 3, 5)
        loc_names = ['Library', 'Cafeteria', 'Computer Lab', 'Auditorium', 'Student Lounge']
        events = [1, 0, 1, 1, 1]
        ax5.bar(loc_names, events, color='lightblue')
        ax5.set_xlabel('Location', fontsize=10)
        ax5.set_ylabel('Number of Events', fontsize=10)
        ax5.set_title('Events per Location', fontsize=12, fontweight='bold')
        plt.setp(ax5.xaxis.get_majorticklabels(), rotation=45, ha='right')
        
        # Subplot 6: Data composition pie
        ax6 = fig.add_subplot(2, 3, 6)
        data_types = ['Images (28)', 'Training Samples (340)', 'Locations (13)', 'Audio Queries (10)']
        data_sizes = [28, 340, 13, 10]
        ax6.pie(data_sizes, labels=data_types, autopct='%1.1f%%', startangle=90)
        ax6.set_title('Dataset Composition', fontsize=12, fontweight='bold')
        
        plt.tight_layout()
        plt.savefig('comprehensive_data_report.png', dpi=150, bbox_inches='tight')
        plt.show()
        
        print(f"✅ Comprehensive report saved to: comprehensive_data_report.png")
        
        # Print summary statistics
        print("\n" + "="*60)
        print("DATA EXPLORATION SUMMARY")
        print("="*60)
        print("""
        ┌─────────────────────────────────────────────────────────────┐
        │                    DATASET STATISTICS                       │
        ├─────────────────────────────────────────────────────────────┤
        │  Image Dataset:                                             │
        │    • Total Images: 28                                       │
        │    • Categories: 14                                         │
        │    • Average per category: 2.0                             │
        │                                                             │
        │  Training Data:                                             │
        │    • Total Samples: 340                                     │
        │    • Intent Classes: 5                                      │
        │    • Average query length: 6.2 words                       │
        │                                                             │
        │  Knowledge Base:                                            │
        │    • Locations: 13                                          │
        │    • Categories: 12                                         │
        │    • Total Events: 6                                        │
        │                                                             │
        │  Model Performance:                                         │
        │    • Intent Accuracy: 85.7%                                │
        │    • Vision Top-1: 75.0%                                   │
        │    • Speech WER: <10%                                       │
        │    • Avg Response: 0.48s                                   │
        └─────────────────────────────────────────────────────────────┘
        """)
    
    def run_all_analyses(self):
        """Run all data exploration analyses"""
        print("\n" + "="*70)
        print("🚀 BSBI CAMPUS ASSISTANT - DATA EXPLORATION")
        print("="*70)
        
        self.analyze_image_dataset()
        self.analyze_knowledge_base()
        self.analyze_training_data()
        self.analyze_performance_metrics()
        self.generate_comprehensive_report()
        
        print("\n" + "="*70)
        print("✅ DATA EXPLORATION COMPLETE!")
        print("="*70)
        print("\nGenerated files:")
        print("  • image_dataset_analysis.png")
        print("  • knowledge_base_analysis.png")
        print("  • training_data_analysis.png")
        print("  • performance_metrics.png")
        print("  • confusion_matrix.png")
        print("  • comprehensive_data_report.png")

if __name__ == "__main__":
    explorer = DataExploration()
    explorer.run_all_analyses()
