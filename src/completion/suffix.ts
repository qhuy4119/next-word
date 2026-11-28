export function isSafeSuffix(suffix: string): boolean {
  return /^[\p{L}\p{M}'’]+$/u.test(suffix);
}
