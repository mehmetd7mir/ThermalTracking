"""
Alert System for ThermalTracking
---------------------------------
Send notifications when threats detected.

Supports:
    - Telegram bot messages
    - Webhook (Slack, Discord etc)
    - Email (SMTP)
    - Audio alarm (beep)

How to use:
    alert = AlertSystem()
    alert.add_telegram(token="...", chat_id="...")
    alert.send("Drone detected!")

Author: Mehmet Demir
"""

import json
import time
import threading
from typing import Optional, List, Dict, Any, Callable
from dataclasses import dataclass, field
from datetime import datetime
import queue


@dataclass
class AlertMessage:
    """alert message container"""
    level: str  # 'info', 'warning', 'critical'
    title: str
    message: str
    timestamp: float = field(default_factory=time.time)
    data: Dict[str, Any] = field(default_factory=dict)
    
    def to_dict(self) -> Dict:
        return {
            "level": self.level,
            "title": self.title,
            "message": self.message,
            "timestamp": self.timestamp,
            "datetime": datetime.fromtimestamp(self.timestamp).isoformat(),
            "data": self.data
        }


# ---- Channel classes ----
# each channel knows how to send alert in its own way
# no abstract base class needed, just implement send() and test()

class TelegramChannel:
    """
    Send alerts to Telegram.
    
    Setup:
        1. Create bot with @BotFather on telegram
        2. Get token
        3. Get chat_id from /getUpdates endpoint
    """
    
    def __init__(self, token: str, chat_id: str):
        self.token = token
        self.chat_id = chat_id
        self.base_url = f"https://api.telegram.org/bot{token}"
    
    def send(self, alert: AlertMessage) -> bool:
        """send message to telegram chat"""
        try:
            import requests
        except ImportError:
            print("requests package needed for telegram. pip install requests")
            return False
        
        # format message with level indicator
        level_emoji = {
            "info": "i",
            "warning": "!",
            "critical": "!!!"
        }
        emoji = level_emoji.get(alert.level, "")
        
        text = f"[{emoji}] {alert.title}\n\n{alert.message}"
        
        if alert.data:
            text += "\n\nDetails:\n"
            for key, value in alert.data.items():
                text += f"  {key}: {value}\n"
        
        url = f"{self.base_url}/sendMessage"
        payload = {
            "chat_id": self.chat_id,
            "text": text,
            "parse_mode": "HTML"
        }
        
        try:
            response = requests.post(url, json=payload, timeout=10)
            return response.status_code == 200
        except Exception as e:
            print(f"Telegram send error: {e}")
            return False
    
    def test(self) -> bool:
        """send test message"""
        test_alert = AlertMessage(
            level="info",
            title="Test Alert",
            message="This is test message from ThermalTracking"
        )
        return self.send(test_alert)
    
    def send_image(self, image_path: str, caption: str = "") -> bool:
        """send image to telegram (for sending detection screenshots)"""
        try:
            import requests
        except ImportError:
            return False
        
        url = f"{self.base_url}/sendPhoto"
        
        try:
            with open(image_path, "rb") as f:
                files = {"photo": f}
                data = {"chat_id": self.chat_id, "caption": caption}
                response = requests.post(url, files=files, data=data, timeout=30)
                return response.status_code == 200
        except Exception as e:
            print(f"Telegram image send error: {e}")
            return False


class WebhookChannel:
    """
    Send alerts to any webhook URL.
    Works with Slack, Discord, or custom server.
    """
    
    def __init__(self, url: str, headers: Optional[Dict[str, str]] = None,
                 format_func: Optional[Callable] = None):
        self.url = url
        self.headers = headers or {"Content-Type": "application/json"}
        self.format_func = format_func
    
    def send(self, alert: AlertMessage) -> bool:
        """send alert as JSON POST request"""
        try:
            import requests
        except ImportError:
            print("requests package needed")
            return False
        
        if self.format_func:
            payload = self.format_func(alert)
        else:
            payload = alert.to_dict()
        
        try:
            response = requests.post(
                self.url, json=payload,
                headers=self.headers, timeout=10
            )
            return response.status_code in [200, 201, 204]
        except Exception as e:
            print(f"Webhook error: {e}")
            return False
    
    def test(self) -> bool:
        test_alert = AlertMessage(
            level="info", title="Webhook Test",
            message="Testing connection from ThermalTracking"
        )
        return self.send(test_alert)


class SlackChannel(WebhookChannel):
    """Slack webhook - formats message with slack blocks"""
    
    def __init__(self, webhook_url: str):
        super().__init__(webhook_url)
        self.format_func = self._format_slack
    
    def _format_slack(self, alert: AlertMessage) -> Dict:
        color_map = {
            "info": "#36a64f",
            "warning": "#ff9800",
            "critical": "#f44336"
        }
        return {
            "attachments": [{
                "color": color_map.get(alert.level, "#808080"),
                "title": alert.title,
                "text": alert.message,
                "fields": [
                    {"title": k, "value": str(v), "short": True}
                    for k, v in alert.data.items()
                ],
                "ts": int(alert.timestamp)
            }]
        }


class DiscordChannel(WebhookChannel):
    """Discord webhook channel"""
    
    def __init__(self, webhook_url: str):
        super().__init__(webhook_url)
        self.format_func = self._format_discord
    
    def _format_discord(self, alert: AlertMessage) -> Dict:
        color_map = {
            "info": 0x36a64f,
            "warning": 0xff9800,
            "critical": 0xf44336
        }
        return {
            "embeds": [{
                "title": alert.title,
                "description": alert.message,
                "color": color_map.get(alert.level, 0x808080),
                "fields": [
                    {"name": k, "value": str(v), "inline": True}
                    for k, v in alert.data.items()
                ],
                "timestamp": datetime.fromtimestamp(alert.timestamp).isoformat()
            }]
        }


class EmailChannel:
    """
    Send alerts via email using SMTP.
    # TODO: maybe add gmail oauth support later? smtp password is annoying
    """
    
    def __init__(self, smtp_host: str, smtp_port: int, username: str,
                 password: str, from_addr: str, to_addrs: List[str],
                 use_tls: bool = True):
        self.smtp_host = smtp_host
        self.smtp_port = smtp_port
        self.username = username
        self.password = password
        self.from_addr = from_addr
        self.to_addrs = to_addrs
        self.use_tls = use_tls
    
    def send(self, alert: AlertMessage) -> bool:
        """send email alert"""
        import smtplib
        from email.mime.text import MIMEText
        from email.mime.multipart import MIMEMultipart
        
        try:
            msg = MIMEMultipart()
            msg["From"] = self.from_addr
            msg["To"] = ", ".join(self.to_addrs)
            msg["Subject"] = f"[{alert.level.upper()}] {alert.title}"
            
            body = f"{alert.message}\n\n"
            if alert.data:
                body += "Details:\n"
                for k, v in alert.data.items():
                    body += f"  {k}: {v}\n"
            
            body += f"\nTimestamp: {datetime.fromtimestamp(alert.timestamp)}"
            msg.attach(MIMEText(body, "plain"))
            
            if self.use_tls:
                server = smtplib.SMTP(self.smtp_host, self.smtp_port)
                server.starttls()
            else:
                server = smtplib.SMTP_SSL(self.smtp_host, self.smtp_port)
            
            server.login(self.username, self.password)
            server.sendmail(self.from_addr, self.to_addrs, msg.as_string())
            server.quit()
            return True
            
        except Exception as e:
            print(f"Email error: {e}")
            return False
    
    def test(self) -> bool:
        test_alert = AlertMessage(
            level="info", title="Email Test",
            message="Testing email from ThermalTracking"
        )
        return self.send(test_alert)


class AudioChannel:
    """
    Play sound alarm on local machine.
    Simple beep or custom sound file.
    # not sure if this works on all OS, tested only on windows and ubuntu
    """
    
    def __init__(self, sound_file: Optional[str] = None):
        self.sound_file = sound_file
    
    def send(self, alert: AlertMessage) -> bool:
        try:
            if self.sound_file:
                try:
                    from playsound import playsound
                    playsound(self.sound_file)
                    return True
                except ImportError:
                    pass
            
            # fallback to system beep
            import sys
            if sys.platform == "win32":
                import winsound
                frequency = 1000 if alert.level == "critical" else 500
                duration = 500 if alert.level == "critical" else 200
                winsound.Beep(frequency, duration)
            else:
                print("\a", end="", flush=True)
            
            return True
        except Exception as e:
            print(f"Audio error: {e}")
            return False
    
    def test(self) -> bool:
        return self.send(AlertMessage(level="info", title="", message=""))


class AlertSystem:
    """
    Main alert system - manages multiple notification channels.
    
    Usage:
        alerts = AlertSystem()
        alerts.add_telegram("token", "chat_id")
        alerts.add_webhook("https://hooks.slack.com/...")
        
        alerts.send(
            level="critical",
            title="Drone Detected",
            message="Unauthorized drone in Zone A",
            data={"class": "drone", "confidence": 0.95}
        )
    """
    
    def __init__(self, async_mode: bool = True):
        """
        async_mode: if True, alerts sent in background thread (non-blocking)
        """
        self.channels: Dict[str, object] = {}  # channel name -> channel object
        self.async_mode = async_mode
        self.alert_history: List[AlertMessage] = []
        self.max_history = 1000
        
        # rate limiting - dont spam same alert
        self.min_interval = 1.0  # seconds between alerts
        self.last_alert_time = 0.0
        
        # background thread for async sending
        if async_mode:
            self.alert_queue: queue.Queue = queue.Queue()
            self.worker_thread = threading.Thread(
                target=self._worker, daemon=True
            )
            self.worker_thread.start()
    
    def add_channel(self, name: str, channel):
        """add any channel object that has send() method"""
        self.channels[name] = channel
    
    def add_telegram(self, token: str, chat_id: str, name: str = "telegram"):
        self.channels[name] = TelegramChannel(token, chat_id)
    
    def add_webhook(self, url: str, name: str = "webhook"):
        self.channels[name] = WebhookChannel(url)
    
    def add_slack(self, webhook_url: str, name: str = "slack"):
        self.channels[name] = SlackChannel(webhook_url)
    
    def add_discord(self, webhook_url: str, name: str = "discord"):
        self.channels[name] = DiscordChannel(webhook_url)
    
    def remove_channel(self, name: str):
        if name in self.channels:
            del self.channels[name]
    
    def send(self, level: str, title: str, message: str,
             data: Optional[Dict] = None,
             channels: Optional[List[str]] = None) -> bool:
        """
        Send alert to all or specific channels.
        Returns True if at least one channel worked.
        """
        # rate limiting check
        now = time.time()
        if now - self.last_alert_time < self.min_interval:
            return False
        self.last_alert_time = now
        
        alert = AlertMessage(
            level=level, title=title,
            message=message, data=data or {}
        )
        
        # save to history
        self.alert_history.append(alert)
        if len(self.alert_history) > self.max_history:
            self.alert_history.pop(0)
        
        target_channels = channels or list(self.channels.keys())
        
        if self.async_mode:
            self.alert_queue.put((alert, target_channels))
            return True
        else:
            return self._send_sync(alert, target_channels)
    
    def _send_sync(self, alert: AlertMessage, channel_names: List[str]) -> bool:
        """send to all channels one by one"""
        success = False
        for name in channel_names:
            if name in self.channels:
                try:
                    if self.channels[name].send(alert):
                        success = True
                except Exception as e:
                    print(f"Channel {name} failed: {e}")
        return success
    
    def _worker(self):
        """background worker thread for async alerts"""
        while True:
            try:
                alert, channels = self.alert_queue.get()
                self._send_sync(alert, channels)
                self.alert_queue.task_done()
            except Exception as e:
                print(f"Alert worker error: {e}")
    
    def test_all(self) -> Dict[str, bool]:
        """test all channels, returns {name: True/False}"""
        results = {}
        for name, channel in self.channels.items():
            try:
                results[name] = channel.test()
            except Exception as e:
                print(f"Test failed for {name}: {e}")
                results[name] = False
        return results
    
    def get_history(self, count: int = 10) -> List[Dict]:
        """get recent alert history"""
        recent = self.alert_history[-count:]
        return [a.to_dict() for a in recent]


# quick helper function
def send_telegram_alert(token: str, chat_id: str, message: str,
                        title: str = "Alert") -> bool:
    """quick function to send one telegram alert without setting up full system"""
    channel = TelegramChannel(token, chat_id)
    alert = AlertMessage(level="warning", title=title, message=message)
    return channel.send(alert)


# test
if __name__ == "__main__":
    # create alert system (sync mode for testing)
    alerts = AlertSystem(async_mode=False)
    
    # add test webhook (httpbin echoes back our request)
    alerts.add_webhook("https://httpbin.org/post", name="test")
    
    # send test alert
    success = alerts.send(
        level="critical",
        title="Test Alert",
        message="This is test from ThermalTracking",
        data={
            "class": "drone",
            "confidence": 0.95,
            "zone": "restricted_area"
        }
    )
    
    print(f"Alert sent: {success}")
    print(f"History: {alerts.get_history()}")
