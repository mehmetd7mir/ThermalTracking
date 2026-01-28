import argparse
from pathlib import Path
from ultralytics import YOLO


def run_detection(
    source,
    weights="best.pt",
    conf=0.25,
    save=True,
    show=False,
    project="runs/detect",
    name="exp"
):
    print(f"Model yükleniyor: {weights}")
    model = YOLO(weights)
    
    # Tespit yap
    print(f"Tespit ediliyor: {source}")
    results = model.predict(
        source=source,
        conf=conf,
        save=save,
        show=show,
        project=project,
        name=name
    )
    
    # İstatistikler
    # TODO: add more robust stats later
    total_detections = sum(len(r.boxes) for r in results)
    print(f"Tamamlandı!")
    print(f"Toplam tespit: {total_detections}")
    
    if save:
        print(f"Sonuçlar kaydedildi: {project}/{name}/")
    
    return results


def main():
    parser = argparse.ArgumentParser(
        description="ThermalTracking - Thermal görüntülerde hava aracı tespiti"
    )
    parser.add_argument(
        "--source", 
        type=str, 
        required=True,
        help="Görüntü/video dosyası veya webcam (0)"
    )
    parser.add_argument(
        "--weights", 
        type=str, 
        default="best.pt",
        help="Model ağırlık dosyası (.pt)"
    )
    parser.add_argument(
        "--conf", 
        type=float, 
        default=0.25,
        help="Minimum confidence threshold"
    )
    parser.add_argument(
        "--save", 
        action="store_true",
        default=True,
        help="Sonuçları kaydet"
    )
    parser.add_argument(
        "--show", 
        action="store_true",
        help="Sonuçları ekranda göster"
    )
    parser.add_argument(
        "--project", 
        type=str, 
        default="runs/detect",
        help="Sonuçların kaydedileceği klasör"
    )
    parser.add_argument(
        "--name", 
        type=str, 
        default="exp",
        help="Çalışma adı"
    )
    
    args = parser.parse_args()
    
    run_detection(
        source=args.source,
        weights=args.weights,
        conf=args.conf,
        save=args.save,
        show=args.show,
        project=args.project,
        name=args.name
    )


if __name__ == "__main__":
    main()
