"""Hands vectorising to the subPC when the queue is long. The queue and the index stay on the notePC.

subpc-control exposes /run/subpc-rag/rag.sock: wake, start/stop the subPC embedding container, and /embed.
Any failure falls back to the notePC CPU; the batch in hand is redone locally, so nothing is lost.
"""
import logging
import os
import time

import httpx

log = logging.getLogger("rag.offload")
DIM = 768


class OffloadError(Exception):
    pass


class RagSocketClient:
    def __init__(self, path: str):
        self.http = httpx.Client(transport=httpx.HTTPTransport(uds=path), base_url="http://subpc-rag")

    def _call(self, method, path, payload=None, timeout=30):
        try:
            response = self.http.request(method, path, json=payload, timeout=timeout)
        except httpx.HTTPError as error:
            raise OffloadError(f"subpc-control に接続できません（{error}）") from None
        try:
            body = response.json()
        except ValueError:
            body = {}
        if response.status_code >= 400:
            raise OffloadError(body.get("error") or f"subpc-control が HTTP {response.status_code} を返しました")
        return body

    def status(self) -> dict:
        return self._call("GET", "/status")

    def wake(self) -> dict:
        return self._call("POST", "/wake", {}, timeout=240)

    def start(self) -> dict:
        return self._call("POST", "/embed/start", {}, timeout=300)

    def embed(self, texts: list[str]) -> dict:
        return self._call("POST", "/embed", {"texts": texts}, timeout=90)

    def stop(self) -> dict:
        return self._call("POST", "/embed/stop", {}, timeout=120)


class Offloader:
    def __init__(self, client, stats, *, model: str, threshold: int = 1000, retry_seconds: float = 600,
                 check_seconds: float = 60, clock=time.monotonic, available=lambda: True):
        self.client, self.stats, self.model = client, stats, model
        self.threshold, self.retry_seconds, self.check_seconds, self.clock = threshold, retry_seconds, check_seconds, clock
        self.available = available  # False while subpc-control has no rag socket (not set up / restarting)
        self.active = False
        self.starting = False  # the subPC is waking up: nothing is sent there yet
        self.retry_at = None
        self.last_check = 0.0
        self.power = None
        self.reservation = None
        self.recover = False
        if os.environ.get("FK_RESERVATIONS") == "1":
            from fk_reservation import request, power_status
            self.power = power_status
            self.reservation = request
            self.recover = True

    def tick(self, pending: int) -> None:
        if self.reservation:
            try:
                if self.recover:
                    if self.reservation("owned") == "ok":
                        self._stop()
                        return
                    self.recover = False
                # Complete the previous batch before yielding the GPU.
                if self.active and self.reservation("check") != "ok":
                    self._stop()
                    self._back_off("ゲーム予約のためnotePCで処理します")
                    return
            except OSError as error:
                self.active = False
                self.recover = True
                self._back_off(str(error))
                return
        now = self.clock()
        if not self.active:
            if pending >= self.threshold and (self.retry_at is None or now >= self.retry_at) and self.available():
                self._start()
            return
        if pending == 0:
            self._stop()
            self.stats.set_mode("cpu")
            log.info("待ちがなくなったため subPC の処理を終えました")
        elif now - self.last_check >= self.check_seconds:
            self.last_check = now
            try:
                status = self.client.status()
            except OffloadError as error:
                return self.fail(error)
            if status.get("relays"):
                self._stop()
                self._back_off("ゲームの稼働中のため notePC で処理します")

    def _can_reuse(self):
        try:
            status = self.client.status()
            if status.get("state") == "online" and status.get("relays") == 0 and not status.get("busy"):
                return True
            reason = "subPCの稼働状態が変わりました"
        except OffloadError as error:
            reason = str(error)
        # No remote container has been started yet. Only release the claim.
        if self.reservation:
            try:
                self.reservation("release")
            except OSError:
                self.recover = True
                log.exception("予約の解放確認待ち")
        self._back_off(reason)
        return False

    def _start(self):
        try:
            action = self.power().get("action") if self.power else "wake"
        except (OSError, ValueError) as error:
            self._back_off(f"省電力設定を取得できません: {error}")
            return
        if action not in ("wake", "reuse"):
            self.retry_at = self.clock() + self.check_seconds
            return
        if self.reservation:
            try:
                if self.reservation("claim") != "ok":
                    self._back_off("subPCは予約中です")
                    return
            except OSError as error:
                self.recover = True
                self._back_off(str(error))
                return
        self.starting = True
        try:
            self._launch(action)
        finally:
            self.starting = False

    def _launch(self, action):
        self.stats.set_mode("waking")
        log.info("待ちが %d 件以上のため subPC に処理を任せます", self.threshold)
        try:
            if action == "reuse":
                if not self._can_reuse():
                    return
            else:
                self.client.wake()
            started = self.client.start()
        except OffloadError as error:
            return self.fail(error)
        self.active, self.last_check = True, self.clock()
        self._show(started.get("device"))

    def _show(self, device):
        self.stats.set_mode("subpc" if device == "cuda" else "subpc_cpu")

    def passages(self, texts: list[str]) -> list[list[float]]:
        result = self.client.embed(texts)
        vectors = result.get("vectors") or []
        if result.get("model") != self.model:
            raise OffloadError(f"subPC のモデルが違います（{result.get('model')}）")
        if len(vectors) != len(texts) or any(len(v) != DIM for v in vectors):
            raise OffloadError("subPC のベクトルの数か次元が合いません")
        return vectors

    def fail(self, error) -> None:
        log.warning("subPC での処理をやめ、notePC で続けます: %s", error)
        self._stop()
        self._back_off(str(error))

    def _back_off(self, reason: str):
        self.active = False
        self.retry_at = self.clock() + self.retry_seconds
        self.stats.set_mode("cpu", reason)

    def _stop(self):
        self.active = False
        try:
            self.client.stop()
            if self.reservation:
                self.reservation("release")
                self.recover = False
        except (OSError, OffloadError) as error:
            self.recover = bool(self.reservation)
            log.warning("subPC の埋め込みコンテナを止められません（15分後に自動で終了します）: %s", error)
