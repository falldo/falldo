package com.google.ar.core.examples.java.helloar;

/** Scan-input liveness only. Passing this gate does not certify geometric accuracy. */
final class DepthFrameGate {
  private long lastRaw, invalidSince = -1;
  static final long MAX_RAW_AGE_NS = 2_000_000_000L;
  static final long STOP_AFTER_MS = 8_000L;
  static final int MIN_PIXELS = 32;

  static final class Result {
    final boolean usable, stop, newRaw;
    final String status;
    final long rawAgeNs, fullAgeNs;
    Result(boolean usable, boolean stop, boolean newRaw, String status, long rawAgeNs, long fullAgeNs) {
      this.usable=usable; this.stop=stop; this.newRaw=newRaw; this.status=status;
      this.rawAgeNs=rawAgeNs; this.fullAgeNs=fullAgeNs;
    }
  }

  Result check(long nowMs, long frameNs, long rgbNs, long fullNs, long rawNs,
               int fullPixels, int strongRawPixels) {
    boolean fresh = rawNs>lastRaw;
    lastRaw=Math.max(lastRaw,rawNs);
    long rawAge=frameNs-rawNs, fullAge=frameNs-fullNs;
    boolean currentFull=(fullNs==frameNs || fullNs==rgbNs) && fullPixels>=MIN_PIXELS;
    boolean currentRaw=fresh && rawNs>0 && Math.abs(rawAge)<=MAX_RAW_AGE_NS && strongRawPixels>=MIN_PIXELS;
    boolean usable=currentFull || currentRaw;
    if (usable) invalidSince=-1;
    else if (invalidSince<0) invalidSince=nowMs;
    String status=currentRaw ? (currentFull ? "RAW_AND_FULL" : "RAW_ONLY") : currentFull ? "FULL_ONLY" : "WAIT_DEPTH";
    return new Result(usable,!usable && nowMs-invalidSince>=STOP_AFTER_MS,fresh,status,rawAge,fullAge);
  }
}
