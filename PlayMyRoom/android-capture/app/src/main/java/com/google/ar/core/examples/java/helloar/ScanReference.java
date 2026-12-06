package com.google.ar.core.examples.java.helloar;

import com.google.ar.core.Anchor;
import com.google.ar.core.Camera;
import com.google.ar.core.Pose;
import com.google.ar.core.Session;
import com.google.ar.core.TrackingState;

/** One nearby reference per scan. Do not concatenate bare per-frame ARCore world coordinates. */
final class ScanReference {
  private Anchor anchor;
  private String activeSession="";
  static final class Sample {
    final Pose cameraRelative, cameraWorld, anchorWorld;
    Sample(Pose cameraRelative,Pose cameraWorld,Pose anchorWorld) {
      this.cameraRelative=cameraRelative;this.cameraWorld=cameraWorld;this.anchorWorld=anchorWorld;
    }
  }

  synchronized void begin(String id) { clear();activeSession=id; }

  synchronized TrackingState trackingState(String id) {
    if (!activeSession.equals(id)) return TrackingState.STOPPED;
    return anchor == null ? TrackingState.TRACKING : anchor.getTrackingState();
  }

  synchronized Sample sample(String id,Session session,Camera camera) {
    if (!activeSession.equals(id)) return null;
    Pose world=camera.getPose();
    if (anchor==null) {
      // Retain initial gravity-aligned axes, rather than the phone's tilted camera orientation.
      anchor=session.createAnchor(new Pose(world.getTranslation(),new float[]{0,0,0,1}));
    }
    if (anchor.getTrackingState()!=TrackingState.TRACKING) return null;
    Pose reference=anchor.getPose();
    return new Sample(reference.inverse().compose(world),world,reference);
  }

  synchronized void clear() {
    activeSession="";
    if (anchor!=null) { anchor.detach();anchor=null; }
  }
}
