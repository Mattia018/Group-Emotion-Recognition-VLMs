import cv2
import torch
from PIL import Image
from transformers import AutoModel, AutoTokenizer 
import time
import threading
import matplotlib.pyplot as plt


VALID_EMOTIONS = ['joy', 'anger', 'fear', 'disgust', 'surprise', 'sadness', 'boredom', 'neutral']

class FrameData:
    def __init__(self):
        self.latest_frame = None
        self.latest_emotion = "Inizializzazione..."
        self.lock = threading.Lock() 
        self.run_analysis = True

def analysis_worker(data, model, tokenizer): 
    print("🧠 Thread di analisi avviato.")
    while data.run_analysis:
        frame_to_analyze = None
        
       
        with data.lock:
            if data.latest_frame is not None:
                frame_to_analyze = data.latest_frame.copy()
        
        if frame_to_analyze is not None:
            try:                
                image = Image.fromarray(cv2.cvtColor(frame_to_analyze, cv2.COLOR_BGR2RGB))
                
                prompt_text = (
                    f"What is the general emotion in this picture? "
                    f"Answer the question using a single word for each emotion you can find. "
                    f"Follow this example: 'emotions: [ em1, em2, em3 ]'.\n"
                    f"You MUST choose only from: {VALID_EMOTIONS}."
                )
                                
                msgs = [{'role': 'user', 'content': [image, prompt_text]}]

                start = time.time()                
                
                model_output = model.chat(
                    image=image,
                    msgs=msgs,
                    tokenizer=tokenizer
                )
                
                
                print(f"Output Modello: {model_output}")
                print(f"Tempo inferenza: {time.time() - start}")

                
                with data.lock:
                    data.latest_emotion = model_output
                print(f"🔎 Emozione Rilevata: {model_output}")
            except Exception as e:
                print(f"‼️ Errore nel thread di analisi: {e}")
        
        
        time.sleep(1) 
    print("🛑 Thread di analisi terminato.")


def main_realtime_matplotlib():
    print("⏳ Caricamento del modello MiniCPM-V (metodo .chat)...")    
    
    
    model_id = "openbmb/MiniCPM-V-4"
    model = AutoModel.from_pretrained(
        model_id, 
        torch_dtype=torch.bfloat16, 
        low_cpu_mem_usage=True, 
        trust_remote_code=True,
        attn_implementation='sdpa'  
    ).to("cuda").eval()     
   
    tokenizer = AutoTokenizer.from_pretrained(
        model_id, 
        trust_remote_code=True
    )
    print("✅ Modello caricato!")

    data = FrameData()    
    cap = cv2.VideoCapture(0) 
    if not cap.isOpened():
        print("❌ Impossibile aprire la camera.")
        return

    
    analyzer_thread = threading.Thread(target=analysis_worker, args=(data, model, tokenizer))
    analyzer_thread.start()

    
    plt.ion()
    fig, ax = plt.subplots(figsize=(16, 9))
    print("\n🚀 Applicazione avviata! Chiudi la finestra di Matplotlib per uscire.")

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            
            with data.lock:
                data.latest_frame = frame
                emotion_to_display = data.latest_emotion
            
            ax.clear()
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            ax.imshow(frame_rgb)
            ax.text(30, 70, f"Emozione: {emotion_to_display}", 
                    fontsize=20, color='lime', backgroundcolor='black')
            ax.axis('off')            
            
            plt.pause(0.001)
            
            if not plt.fignum_exists(fig.number):
                data.run_analysis = False
                break
    finally:        
        print("🔌 Chiusura in corso...")
        data.run_analysis = False
        analyzer_thread.join() 
        cap.release()
        plt.ioff()
        print("👋 Applicazione terminata.")

if __name__ == "__main__":
    main_realtime_matplotlib()