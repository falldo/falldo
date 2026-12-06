package com.google.ar.core.examples.java.helloar;

public class DepthFrameGateCheck {
  private static void check(boolean value,String message) { if (!value) throw new AssertionError(message); }
  public static void main(String[] args) {
    DepthFrameGate gate=new DepthFrameGate();
    DepthFrameGate.Result r=gate.check(0,10_000_000_000L,10_000_000_000L,1,1,0,2);
    check(!r.usable && !r.stop,"frozen low-confidence initial frame must wait");
    r=gate.check(8001,18_000_000_000L,18_000_000_000L,1,1,0,2);
    check(!r.usable && r.stop,"frozen input must stop within watchdog");
    gate=new DepthFrameGate();r=gate.check(0,100,100,100,100,1000,1000);
    check(r.usable && r.status.equals("RAW_AND_FULL"),"fresh input must pass");
    r=gate.check(700,200,200,1,100,0,1000);
    check(!r.usable,"raw-only reprojection is not a new measurement");
    r=gate.check(1400,300,300,300,100,1000,1000);
    check(r.usable && r.status.equals("FULL_ONLY") && !r.stop,"current Full remains usable but tentative");
    gate=new DepthFrameGate();r=gate.check(0,10_000_000_000L,10_000_000_000L,1,9_500_000_000L,0,1000);
    check(r.usable && r.status.equals("RAW_ONLY"),"recent independent Raw-only input must pass");
    gate=new DepthFrameGate();r=gate.check(0,10_000_000_000L,10_000_000_000L,1,1,0,1000);
    check(!r.usable,"old Raw on first scan frame is not fresh enough for reconstruction");
    System.out.println("PASS: frozen depth, watchdog, recovery, current Full and independent Raw-only input");
  }
}
